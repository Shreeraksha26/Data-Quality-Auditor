"""
data_quality_auditor.py
GenAI-Powered Data Quality Auditor — single-file version for VS Code.

Everything (statistical profiling + Gemini integration + Streamlit UI)
lives in this one file so it's easy to open, read top-to-bottom, and run.

SETUP (one-time):
    1. pip install streamlit pandas numpy google-genai
       (NOTE: the package is "google-genai", NOT "google-generativeai" —
       Google deprecated the old package in 2025-2026. If you previously
       installed google-generativeai, it's fine to leave it installed,
       this file just doesn't use it.)
    2. Get a free Gemini API key: https://aistudio.google.com/app/apikey

RUN (every time):
    streamlit run data_quality_auditor.py

This does NOT run like a normal python script (python data_quality_auditor.py
will not work correctly) — it must be launched with the `streamlit run`
command above, which starts a local web server and opens your browser.
"""

import re
import pandas as pd
import numpy as np
import streamlit as st
from google import genai


# =========================================================================
# SECTION 1: STATISTICAL PROFILING ENGINE (pure pandas, no LLM, no API)
# =========================================================================

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def profile_dataframe(df: pd.DataFrame) -> dict:
    """Run a full data-quality profile on a dataframe."""
    report = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": {},
        "duplicates": {},
    }

    dup_count = int(df.duplicated().sum())
    report["duplicates"] = {
        "duplicate_row_count": dup_count,
        "duplicate_pct": round(dup_count / len(df) * 100, 2) if len(df) else 0,
    }

    for col in df.columns:
        report["columns"][col] = _profile_column(df, col)

    return report


def _profile_column(df: pd.DataFrame, col: str) -> dict:
    series = df[col]
    n = len(series)
    null_count = int(series.isna().sum())

    col_report = {
        "dtype": str(series.dtype),
        "null_count": null_count,
        "null_pct": round(null_count / n * 100, 2) if n else 0,
        "unique_count": int(series.nunique(dropna=True)),
        "issues": [],
    }

    non_null = series.dropna()

    # ---- Numeric column checks ----
    if pd.api.types.is_numeric_dtype(series):
        col_report["min"] = float(non_null.min()) if len(non_null) else None
        col_report["max"] = float(non_null.max()) if len(non_null) else None
        col_report["mean"] = round(float(non_null.mean()), 2) if len(non_null) else None
        col_report["std"] = round(float(non_null.std()), 2) if len(non_null) else None

        outliers = _detect_outliers_iqr(non_null)
        if len(outliers) > 0:
            col_report["issues"].append({
                "type": "outliers",
                "count": len(outliers),
                "sample_values": outliers[:5].tolist(),
            })

        if col.lower() in ("age", "salary", "price", "score", "performance_score",
                            "quantity", "amount", "count"):
            negatives = non_null[non_null < 0]
            if len(negatives) > 0:
                col_report["issues"].append({
                    "type": "invalid_negative",
                    "count": int(len(negatives)),
                    "sample_values": negatives.tolist()[:5],
                })

        if "age" in col.lower():
            bad_age = non_null[(non_null < 16) | (non_null > 100)]
            if len(bad_age) > 0:
                col_report["issues"].append({
                    "type": "implausible_range",
                    "count": int(len(bad_age)),
                    "sample_values": bad_age.tolist()[:5],
                    "context": "age outside plausible working-age range (16-100)",
                })

        if "score" in col.lower():
            typical_max = non_null[non_null <= 5]
            if len(typical_max) / max(len(non_null), 1) > 0.7:
                over_bound = non_null[non_null > 5]
                if len(over_bound) > 0:
                    col_report["issues"].append({
                        "type": "implausible_range",
                        "count": int(len(over_bound)),
                        "sample_values": over_bound.tolist()[:5],
                        "context": "most values fall in a 0-5 scale but some exceed it",
                    })

    # ---- String/text column checks ----
    # is_string_dtype covers pandas 3.x's native StringDtype;
    # is_object_dtype covers pandas 2.x, where text columns are 'object'.
    elif pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        if "email" in col.lower():
            invalid_emails = non_null[~non_null.astype(str).str.match(EMAIL_REGEX)]
            if len(invalid_emails) > 0:
                col_report["issues"].append({
                    "type": "invalid_format",
                    "count": int(len(invalid_emails)),
                    "sample_values": invalid_emails.tolist()[:5],
                    "context": "does not match a valid email pattern",
                })

        stripped = non_null.astype(str).str.strip().str.lower()
        if stripped.nunique() < non_null.nunique():
            col_report["issues"].append({
                "type": "inconsistent_formatting",
                "count": int(non_null.nunique() - stripped.nunique()),
                "context": "case/whitespace inconsistencies create near-duplicate categories",
            })

    if col_report["null_pct"] > 30:
        col_report["issues"].append({
            "type": "high_null_rate",
            "count": null_count,
            "context": f"{col_report['null_pct']}% of values are missing",
        })

    return col_report


def _detect_outliers_iqr(series: pd.Series) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series[(series < lower) | (series > upper)]


def summarize_for_llm(report: dict) -> str:
    """Compact text summary of the profile, sized to be cheap to send to the LLM."""
    lines = [f"Dataset shape: {report['shape']['rows']} rows, {report['shape']['columns']} columns."]

    dup = report["duplicates"]
    if dup["duplicate_row_count"] > 0:
        lines.append(f"Duplicate rows: {dup['duplicate_row_count']} ({dup['duplicate_pct']}%).")

    for col, info in report["columns"].items():
        if not info["issues"] and info["null_count"] == 0:
            continue
        lines.append(f"\nColumn '{col}' (dtype={info['dtype']}, nulls={info['null_count']} [{info['null_pct']}%]):")
        for issue in info["issues"]:
            desc = f"  - {issue['type']}: count={issue.get('count')}"
            if "sample_values" in issue:
                desc += f", examples={issue['sample_values']}"
            if "context" in issue:
                desc += f" ({issue['context']})"
            lines.append(desc)

    return "\n".join(lines)


# =========================================================================
# SECTION 2: GEMINI LLM INTEGRATION
# =========================================================================

MODEL_NAME = "gemini-3.5-flash"  # current GA stable model as of mid-2026

# Google has been retiring Gemini model versions quickly (1.5 and 2.5 are
# already gone for new users as of this writing). If MODEL_NAME above ever
# 404s again, this fallback list tries other current names automatically
# so the app doesn't just break outright.
FALLBACK_MODEL_NAMES = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]

_client = None  # set by configure_gemini() once the user provides an API key


def configure_gemini(api_key: str):
    global _client
    _client = genai.Client(api_key=api_key)


def _generate_with_fallback(prompt: str) -> str:
    if _client is None:
        raise RuntimeError("Gemini client not configured — call configure_gemini(api_key) first.")
    last_error = None
    for name in FALLBACK_MODEL_NAMES:
        try:
            response = _client.models.generate_content(model=name, contents=prompt)
            return response.text
        except Exception as e:
            last_error = e
            continue
    raise last_error


def generate_narrative_report(summary_text: str) -> str:
    prompt = f"""You are a senior data analyst reviewing a data quality profile.
Below is a statistical summary of issues found in a dataset. Write a clear,
professional data-quality report in plain English for a non-technical
stakeholder. For each issue:
- Explain what it means in business terms (not just statistics)
- Explain why it likely happened (data entry error, system bug, merge issue, etc.)
- Rate its severity: Low / Medium / High

Keep it concise, use short paragraphs or bullet points, and end with an
overall data quality score out of 100 with one-sentence justification.

Data quality summary:
{summary_text}
"""
    return _generate_with_fallback(prompt)


def generate_validation_rules(summary_text: str) -> str:
    prompt = f"""You are a data engineer designing validation rules for an
automated data pipeline. Based on the data quality issues below, propose
specific validation rules that should run on every future data load to
catch these problems automatically.

For each rule:
1. State the rule in one plain-English sentence
2. Give a runnable Python (pandas) code snippet that implements it as a
   check returning True/False or a list of failing rows

Output valid Python code blocks using ```python fences for each snippet.
Keep snippets short (3-6 lines) and self-contained assuming a dataframe
called `df`.

Data quality summary:
{summary_text}
"""
    return _generate_with_fallback(prompt)


def answer_custom_question(summary_text: str, question: str) -> str:
    prompt = f"""You are a data analyst assistant. Here is a data quality
profile summary of a dataset:

{summary_text}

Answer this question from the user concisely and specifically, referencing
the actual columns/issues above where relevant:

Question: {question}
"""
    return _generate_with_fallback(prompt)


# =========================================================================
# SECTION 3: STREAMLIT UI
# =========================================================================

st.set_page_config(page_title="GenAI Data Quality Auditor", page_icon="🔍", layout="wide")

st.title("🔍 GenAI-Powered Data Quality Auditor")
st.caption(
    "Upload a dataset. The app statistically profiles it, then uses Gemini "
    "to explain issues in plain English and suggest validation rules — "
    "like a junior analyst doing an overnight data audit."
)

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Free key from https://aistudio.google.com/app/apikey",
    )
    st.markdown("---")
    st.header("Data")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    use_sample = st.checkbox("Use built-in messy sample dataset instead", value=uploaded_file is None)

    st.markdown("---")
    st.caption(
        "This app never sends your raw data to the LLM — only aggregated "
        "statistics and a handful of example flagged values."
    )

# ---- Built-in sample dataset (no external file needed) ----
SAMPLE_CSV = """employee_id,name,age,department,salary,join_date,email,performance_score,city
1001,Ravi Kumar,29,Sales,45000,2021-03-15,ravi.kumar@company.com,4.2,Bangalore
1002,Priya Sharma,34,Marketing,52000,2020-07-22,priya.sharma@company.com,3.8,Mumbai
1003,Amit Patel,,Engineering,68000,2019-11-01,amit.patel@company.com,4.5,Pune
1004,Sneha Reddy,31,Sales,47000,2021-01-10,sneha.reddy@company.com,3.9,Hyderabad
1005,Vikram Singh,45,Engineering,125000,2018-05-19,vikram.singh@company.com,4.7,Bangalore
1006,Anjali Gupta,28,Marketing,-5000,2022-02-28,anjali.gupta@company.com,3.5,Delhi
1007,Rahul Verma,150,Sales,46000,2021-08-14,rahul.verma@company.com,4.0,Chennai
1008,Divya Nair,26,Engineering,61000,2022-06-01,divya.nair@company.com,4.1,Kochi
1009,Karan Mehta,38,Finance,72000,2019-09-23,karan.mehta@company.com,3.7,Mumbai
1010,Pooja Iyer,33,Finance,,2020-12-05,pooja.iyer@company.com,3.9,Chennai
1011,Ravi Kumar,29,Sales,45000,2021-03-15,ravi.kumar@company.com,4.2,Bangalore
1012,Suresh Rao,41,Engineering,89000,2017-04-11,suresh.rao@company.com,4.4,Pune
1013,Neha Joshi,27,Marketing,49000,2022-03-19,neha.joshi@company.com,15.0,Mumbai
1014,Arjun Nair,-5,Sales,48000,2021-11-02,arjun.nair@company.com,3.6,Kochi
1015,Kavya Menon,30,Finance,71000,2019-08-08,kavya.menon,4.0,Hyderabad
1016,Manoj Tiwari,36,Engineering,95000,2018-10-30,manoj.tiwari@company.com,4.3,Bangalore
1017,Deepa Krishnan,29,Marketing,50000,2021-04-25,deepa.krishnan@company.com,3.8,Chennai
1018,Sanjay Yadav,44,Sales,53000,2020-01-17,sanjay.yadav@company.com,4.1,Delhi
1019,Meera Pillai,32,Finance,73000,2019-12-14,meera.pillai@company.com,3.9,Kochi
1020,Rohit Bose,,,60000,2022-07-01,rohit.bose@company.com,,Mumbai
1021,Ritu Kapoor,25,Engineering,58000,2023-01-09,ritu.kapoor@company.com,4.0,Pune
1022,Vinod Chandran,39,Sales,999999,2020-06-06,vinod.chandran@company.com,3.7,Bangalore
1023,Anita Desai,35,Marketing,54000,2020-03-03,anita.desai@company.com,3.9,Mumbai
1024,Anita Desai,35,Marketing,54000,2020-03-03,anita.desai@company.com,3.9,Mumbai
1025,Farhan Sheikh,42,Finance,76000,2018-02-20,farhan.sheikh@company.com,4.2,Hyderabad
"""

import io

df = None
if use_sample:
    df = pd.read_csv(io.StringIO(SAMPLE_CSV))
elif uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

if df is None:
    st.info("Upload a CSV or check 'use built-in messy sample dataset' in the sidebar to begin.")
    st.stop()

st.subheader("Data Preview")
st.dataframe(df.head(15), use_container_width=True)

with st.spinner("Running statistical profiling..."):
    report = profile_dataframe(df)
    summary_text = summarize_for_llm(report)

col1, col2, col3 = st.columns(3)
col1.metric("Rows", report["shape"]["rows"])
col2.metric("Columns", report["shape"]["columns"])
col3.metric("Duplicate rows", report["duplicates"]["duplicate_row_count"])

with st.expander("📊 Raw statistical profile (no LLM used — deterministic)"):
    st.text(summary_text)

st.markdown("---")
st.subheader("🤖 AI-Generated Data Quality Report")

if not api_key:
    st.warning("Enter your free Gemini API key in the sidebar to generate the AI report.")
else:
    tab1, tab2, tab3 = st.tabs(["📄 Narrative Report", "✅ Suggested Validation Rules", "💬 Ask a Question"])

    try:
        configure_gemini(api_key)
    except Exception as e:
        st.error(f"Could not configure Gemini: {e}")
        st.stop()

    with tab1:
        if st.button("Generate narrative report", key="narrative_btn"):
            with st.spinner("Gemini is writing the report..."):
                try:
                    narrative = generate_narrative_report(summary_text)
                    st.markdown(narrative)
                    st.download_button("Download report as Markdown", narrative, file_name="data_quality_report.md")
                except Exception as e:
                    st.error(f"Gemini API error: {e}")

    with tab2:
        if st.button("Generate validation rules", key="rules_btn"):
            with st.spinner("Gemini is drafting validation rules..."):
                try:
                    rules = generate_validation_rules(summary_text)
                    st.markdown(rules)
                    st.download_button("Download rules as Markdown", rules, file_name="validation_rules.md")
                except Exception as e:
                    st.error(f"Gemini API error: {e}")

    with tab3:
        question = st.text_input(
            "Ask anything about this data quality profile",
            placeholder="e.g. Which column is riskiest for a salary analysis?",
        )
        if st.button("Ask", key="ask_btn") and question:
            with st.spinner("Thinking..."):
                try:
                    answer = answer_custom_question(summary_text, question)
                    st.markdown(answer)
                except Exception as e:
                    st.error(f"Gemini API error: {e}")

st.markdown("---")
st.caption("Portfolio project: statistical profiling (pandas) + GenAI explanation layer (Gemini free tier).")
