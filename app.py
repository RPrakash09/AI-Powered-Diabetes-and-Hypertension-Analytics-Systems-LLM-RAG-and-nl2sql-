import streamlit as st
import pandas as pd
import sqlite3
from io import BytesIO
import matplotlib.pyplot as plt

from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Image, Paragraph
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

from agents.nl2sql_agent import generate_sql, clean_sql
from agents.rag_agent import rag_pipeline
from agents.response_generator import generate_final

st.set_page_config(layout="wide")
st.title("🧠 Healthcare Multi-Agent AI Dashboard")

# SESSION STATE
if "df" not in st.session_state:
    st.session_state.df = None

if "hybrid_df" not in st.session_state:
    st.session_state.hybrid_df = None

# -----------------------------
# CHART
# -----------------------------
def create_chart(df, x, y):
    fig, ax = plt.subplots()
    df.plot(kind="bar", x=x, y=y, ax=ax)
    path = "chart.png"
    plt.savefig(path)
    plt.close()
    return path

# -----------------------------
# TEXT PDF
# -----------------------------
def generate_text_pdf(text):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    elements = []
    for line in text.split("\n"):
        elements.append(Paragraph(line, styles["Normal"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# -----------------------------
# SAFE SQL EXECUTION
# -----------------------------
def run_sql(query):
    sql_raw = generate_sql(query)
    sql = clean_sql(sql_raw, query)

    # 🔥 FINAL SAFETY (DON'T REMOVE)
    if not sql.lower().startswith("select"):
        sql = "SELECT * FROM patients LIMIT 100"

    conn = sqlite3.connect("database/healthcare.db")

    try:
        df = pd.read_sql_query(sql, conn)
    except Exception as e:
        st.error(f"SQL Error: {e}")
        df = pd.DataFrame()

    conn.close()

    return sql, df

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3 = st.tabs(["📊 Structured", "📚 Unstructured", "🔥 Hybrid"])

# ==============================
# 📊 STRUCTURED
# ==============================
with tab1:

    query_sql = st.text_input("Enter query", key="structured_query")

    if st.button("Run Structured Query"):

        sql, df = run_sql(query_sql)

        st.session_state.df = df

        st.subheader("🧾 SQL")
        st.code(sql)

    df = st.session_state.df

    if df is not None and not df.empty:

        # FILTER
        col = st.selectbox("Filter Column", df.columns, key="f1")

        if pd.api.types.is_numeric_dtype(df[col]):
            min_val, max_val = float(df[col].min()), float(df[col].max())
            r = st.slider("Range", min_val, max_val, (min_val, max_val), key="f2")
            df = df[(df[col] >= r[0]) & (df[col] <= r[1])]

        st.subheader("📊 Data")
        st.dataframe(df)

        # GRAPH
        numeric = df.select_dtypes(include="number").columns
        chart_path = None

        if len(numeric) >= 2:
            x = st.selectbox("X-axis", numeric, key="sx")
            y = st.selectbox("Y-axis", numeric, index=1, key="sy")

            st.bar_chart(df[[x, y]])
            chart_path = create_chart(df, x, y)

        # PDF
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer)
        elements = []

        data = [df.columns.tolist()] + df.values.tolist()
        table = Table(data)

        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))

        elements.append(table)

        if chart_path:
            elements.append(Image(chart_path, width=400, height=300))

        doc.build(elements)
        buffer.seek(0)

        st.download_button("⬇ Download PDF", buffer, "structured.pdf")

# ==============================
# 📚 UNSTRUCTURED
# ==============================
with tab2:

    query_rag = st.text_input("Ask question", key="rag_query")

    if st.button("Run RAG"):

        ans = rag_pipeline(query_rag)

        st.subheader("🤖 Answer")
        st.write(ans)

        pdf = generate_text_pdf(ans)
        st.download_button("⬇ Download PDF", pdf, "rag.pdf")

# ==============================
# 🔥 HYBRID
# ==============================
with tab3:

    query_hybrid = st.text_input("Enter query", key="hybrid_query")

    if st.button("Run Hybrid Query"):

        sql, df = run_sql(query_hybrid)

        st.session_state.hybrid_df = df
        st.session_state.rag = rag_pipeline(query_hybrid)
        st.session_state.final = generate_final(
            query_hybrid,
            df.to_string(),
            st.session_state.rag,
            None
        )

        st.subheader("🧾 SQL")
        st.code(sql)

    df = st.session_state.hybrid_df

    if df is not None and not df.empty:

        # FILTER
        col = st.selectbox("Filter Column (Hybrid)", df.columns, key="hf1")

        if pd.api.types.is_numeric_dtype(df[col]):
            min_val, max_val = float(df[col].min()), float(df[col].max())
            r = st.slider("Range", min_val, max_val, (min_val, max_val), key="hf2")
            df = df[(df[col] >= r[0]) & (df[col] <= r[1])]

        st.subheader("📊 Data")
        st.dataframe(df)

        # GRAPH
        numeric = df.select_dtypes(include="number").columns
        chart_path = None

        if len(numeric) >= 2:
            x = st.selectbox("X-axis", numeric, key="hx")
            y = st.selectbox("Y-axis", numeric, index=1, key="hy")

            st.bar_chart(df[[x, y]])
            chart_path = create_chart(df, x, y)

        # PDF
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer)
        elements = []

        data = [df.columns.tolist()] + df.values.tolist()
        table = Table(data)

        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))

        elements.append(table)

        if chart_path:
            elements.append(Image(chart_path, width=400, height=300))

        styles = getSampleStyleSheet()

        elements.append(Paragraph("<b>Knowledge:</b>", styles["Normal"]))
        elements.append(Paragraph(st.session_state.get("rag", ""), styles["Normal"]))

        elements.append(Paragraph("<b>Final Response:</b>", styles["Normal"]))
        elements.append(Paragraph(st.session_state.get("final", ""), styles["Normal"]))

        doc.build(elements)
        buffer.seek(0)

        st.download_button("⬇ Download Full Report", buffer, "hybrid.pdf")

        st.subheader("📚 Knowledge")
        st.write(st.session_state.get("rag", ""))

        st.subheader("🤖 Final Response")
        st.write(st.session_state.get("final", ""))