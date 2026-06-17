import html
import os
import sqlite3
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from agents.nl2sql_agent import clean_sql, generate_sql
from agents.rag_agent import rag_pipeline
from agents.response_generator import generate_final
from database.db_setup import create_database
from utils.evaluation import build_evaluation_metrics, elapsed_seconds, start_timer


DB_PATH = "database/healthcare.db"


def ensure_database():
    if not os.path.exists(DB_PATH):
        create_database()


def execute_sql(query):
    sql_raw = generate_sql(query)
    sql = clean_sql(sql_raw, query)

    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(sql, conn)
        return sql, df, None
    except Exception as exc:
        return sql, pd.DataFrame(), str(exc)
    finally:
        conn.close()


def apply_dataframe_filter(df, key_prefix):
    if df.empty:
        return df

    st.markdown("#### Filter")
    columns = df.columns.tolist()
    selected_col = st.selectbox("Filter column", columns, key=f"{key_prefix}_filter_col")

    filtered = df.copy()
    if pd.api.types.is_numeric_dtype(filtered[selected_col]):
        min_value = float(filtered[selected_col].min())
        max_value = float(filtered[selected_col].max())
        if min_value < max_value:
            selected_range = st.slider(
                "Value range",
                min_value=min_value,
                max_value=max_value,
                value=(min_value, max_value),
                key=f"{key_prefix}_range",
            )
            filtered = filtered[
                (filtered[selected_col] >= selected_range[0])
                & (filtered[selected_col] <= selected_range[1])
            ]
    else:
        values = sorted(filtered[selected_col].dropna().astype(str).unique().tolist())
        selected_values = st.multiselect(
            "Allowed values",
            values,
            default=values,
            key=f"{key_prefix}_values",
        )
        filtered = filtered[filtered[selected_col].astype(str).isin(selected_values)]

    return filtered


def build_chart(df, key_prefix):
    if df.empty:
        return None, None

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        st.info("No numeric columns are available for charting.")
        return None, None

    all_cols = df.columns.tolist()

    # 🔥 SMART DEFAULTS
    if len(all_cols) >= 2:
        default_x = all_cols[0]
    else:
        default_x = all_cols[0]

    x_col = st.selectbox(
        "X axis",
        all_cols,
        index=all_cols.index(default_x),
        key=f"{key_prefix}_x"
    )

    # 🔥 REMOVE X FROM Y OPTIONS (CRITICAL FIX)
    y_options = [col for col in numeric_cols if col != x_col]

    if not y_options:
        st.warning("No valid Y-axis column available for plotting.")
        return None, None

    y_col = st.selectbox(
        "Y axis",
        y_options,
        index=0,
        key=f"{key_prefix}_y"
    )

    chart_type = st.selectbox(
        "Graph type",
        ["Bar chart", "Line chart", "Scatter plot"],
        key=f"{key_prefix}_chart_type",
    )

    chart_df = df[[x_col, y_col]].dropna().copy()

    if chart_df.empty:
        st.info("No rows remain after filtering, so the graph cannot be drawn.")
        return None, None

    fig, ax = plt.subplots(figsize=(9, 4.8))

    try:
        if chart_type == "Line chart":
            chart_df.plot(kind="line", x=x_col, y=y_col, ax=ax, marker="o")
        elif chart_type == "Scatter plot":
            chart_df.plot(kind="scatter", x=x_col, y=y_col, ax=ax)
        else:
            chart_df.plot(kind="bar", x=x_col, y=y_col, ax=ax)

        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"{y_col} by {x_col}")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()

        st.pyplot(fig)

    except Exception as e:
        st.error(f"Chart error: {e}")
        return None, None

    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=150, bbox_inches="tight")
    image_buffer.seek(0)
    plt.close(fig)

    return image_buffer, {"x": x_col, "y": y_col, "type": chart_type}

def _paragraph(text, style):
    safe = html.escape(str(text)).replace("\n", "<br/>")
    return Paragraph(safe, style)


def generate_pdf_report(title, query, sql=None, df=None, answer=None, chart_buffer=None, metrics_df=None):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=28,
        leftMargin=28,
        topMargin=28,
        bottomMargin=28,
    )
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph(title, styles["Title"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph("User Query", styles["Heading2"]))
    elements.append(_paragraph(query, styles["BodyText"]))

    if sql:
        elements.append(Spacer(1, 8))
        elements.append(Paragraph("Generated SQL", styles["Heading2"]))
        elements.append(_paragraph(sql, styles["Code"]))

    if df is not None and not df.empty:
        elements.append(Spacer(1, 8))
        elements.append(Paragraph("Tabular Result", styles["Heading2"]))

        export_df = df.head(50).copy()
        table_data = [export_df.columns.tolist()] + export_df.astype(str).values.tolist()
        page_width = landscape(letter)[0] - 56
        col_width = page_width / max(len(export_df.columns), 1)
        table = Table(table_data, colWidths=[col_width] * len(export_df.columns), repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d1d5db")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(table)

        if len(df) > 50:
            elements.append(Spacer(1, 6))
            elements.append(_paragraph(f"Showing first 50 of {len(df)} rows in the PDF.", styles["BodyText"]))

    if chart_buffer:
        elements.append(PageBreak())
        elements.append(Paragraph("Graph", styles["Heading2"]))
        chart_buffer.seek(0)
        elements.append(Image(chart_buffer, width=560, height=300))

    if metrics_df is not None and not metrics_df.empty:
        elements.append(Spacer(1, 10))
        elements.append(Paragraph("Evaluation Metrics", styles["Heading2"]))
        export_metrics = metrics_df.astype(str)
        table_data = [export_metrics.columns.tolist()] + export_metrics.values.tolist()
        page_width = landscape(letter)[0] - 56
        metric_col_width = page_width / max(len(export_metrics.columns), 1)
        metric_table = Table(
            table_data,
            colWidths=[metric_col_width] * len(export_metrics.columns),
            repeatRows=1,
        )
        metric_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#374151")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d1d5db")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(metric_table)

    if answer:
        elements.append(Spacer(1, 10))
        elements.append(Paragraph("Generated Insight", styles["Heading2"]))
        elements.append(_paragraph(answer, styles["BodyText"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer


def render_structured_tab():
    st.subheader("Structured healthcare analytics")
    st.caption("Ask questions such as: show average glucose level only for female")

    query = st.text_input("Enter structured query", key="structured_query")
    run = st.button("Run Structured Query", type="primary")

    if run:
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            started = start_timer()
            sql, df, error = execute_sql(query)
            metrics = build_evaluation_metrics(
                "structured",
                elapsed_seconds(started),
                query=query,
                df=df,
                sql=sql,
                sql_error=error,
            )
            st.session_state.structured = {
                "query": query,
                "sql": sql,
                "df": df,
                "error": error,
                "chart": None,
                "metrics": metrics,
            }

    result = st.session_state.get("structured")
    if not result:
        return

    st.markdown("#### Generated SQL")
    st.code(result["sql"], language="sql")

    if result["error"]:
        st.error(result["error"])
        return

    filtered_df = apply_dataframe_filter(result["df"], "structured")
    st.markdown("#### Tabular Data")
    st.dataframe(filtered_df, use_container_width=True)

    st.markdown("#### Graph")
    chart_buffer, chart_meta = build_chart(filtered_df, "structured")
    st.session_state.structured["chart"] = chart_buffer

    st.markdown("#### Evaluation Metrics")
    st.dataframe(result["metrics"], use_container_width=True, hide_index=True)

    pdf = generate_pdf_report(
        "Structured Healthcare Analytics Report",
        result["query"],
        sql=result["sql"],
        df=filtered_df,
        chart_buffer=chart_buffer,
        metrics_df=result["metrics"],
    )
    st.download_button(
        "Download Structured PDF Report",
        data=pdf,
        file_name="structured_healthcare_report.pdf",
        mime="application/pdf",
    )


def render_unstructured_tab():
    st.subheader("Unstructured medical knowledge")
    st.caption("Ask questions such as: what are the average age of diabetes and major reason of diabetes")

    query = st.text_input("Enter medical knowledge query", key="unstructured_query")
    run = st.button("Run Unstructured Query", type="primary")

    if run:
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Retrieving knowledge and generating answer..."):
                started = start_timer()
                rag_result = rag_pipeline(query, return_metadata=True)
                response_time = elapsed_seconds(started)
            metrics = build_evaluation_metrics(
                "unstructured",
                response_time,
                query=query,
                retrieved_count=rag_result["retrieved_count"],
                requested_k=rag_result["requested_k"],
                retrieved_texts=rag_result["retrieved_texts"],
            )
            st.session_state.unstructured = {
                "query": query,
                "answer": rag_result["answer"],
                "metrics": metrics,
            }

    result = st.session_state.get("unstructured")
    if not result:
        return

    st.markdown("#### Generated Answer")
    st.write(result["answer"])

    st.markdown("#### Evaluation Metrics")
    st.dataframe(result["metrics"], use_container_width=True, hide_index=True)

    pdf = generate_pdf_report(
        "Unstructured Healthcare Knowledge Report",
        result["query"],
        answer=result["answer"],
        metrics_df=result["metrics"],
    )
    st.download_button(
        "Download Unstructured PDF Report",
        data=pdf,
        file_name="unstructured_healthcare_report.pdf",
        mime="application/pdf",
    )


def render_hybrid_tab():
    st.subheader("Hybrid SQL plus medical knowledge")
    st.caption("Ask combined questions such as: show average glucose by gender and explain diabetes reasons")

    query = st.text_input("Enter hybrid query", key="hybrid_query")
    run = st.button("Run Hybrid Query", type="primary")

    if run:
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            started = start_timer()
            # 🔥 STEP 1: Split structured + unstructured parts
            structured_part = query.split("and")[0]

            # 🔥 SQL execution
            sql, df, error = execute_sql(structured_part)

            # 🔥 RAG execution
            rag_result = rag_pipeline(query, return_metadata=True)
            rag_answer = rag_result["answer"]

            # 🔥 Final combined response
            final_answer = generate_final(
                query=query,
                sql=df.head(20).to_string(index=False) if not df.empty else "No SQL rows returned.",
                rag=rag_answer,
                pred=None,
            )
            metrics = build_evaluation_metrics(
                "hybrid",
                elapsed_seconds(started),
                query=query,
                df=df,
                sql=sql,
                sql_error=error,
                retrieved_count=rag_result["retrieved_count"],
                requested_k=rag_result["requested_k"],
                retrieved_texts=rag_result["retrieved_texts"],
            )

            st.session_state.hybrid = {
                "query": query,
                "sql": sql,
                "df": df,
                "error": error,
                "rag": rag_answer,
                "final": final_answer,
                "metrics": metrics,
            }

    result = st.session_state.get("hybrid")
    if not result:
        return

    # ✅ SHOW SQL
    st.markdown("#### Generated SQL")
    st.code(result["sql"], language="sql")

    if result["error"]:
        st.error(result["error"])
        return

    # ✅ TABLE
    filtered_df = apply_dataframe_filter(result["df"], "hybrid")

    st.markdown("#### Tabular Data")
    if filtered_df.empty:
        st.info("No structured data available for this query.")
    else:
        st.dataframe(filtered_df, use_container_width=True)

    # ✅ RAG OUTPUT
    st.markdown("#### Retrieved Medical Knowledge")
    st.write(result["rag"])

    # ✅ FINAL COMBINED REPORT
    st.markdown("#### Final Combined Report")
    st.write(result["final"])

    st.markdown("#### Evaluation Metrics")
    st.dataframe(result["metrics"], use_container_width=True, hide_index=True)

    # ✅ PDF (NO GRAPH)
    pdf = generate_pdf_report(
        "Hybrid Healthcare Analytics Report",
        result["query"],
        sql=result["sql"],
        df=filtered_df,
        answer=f"Medical knowledge:\n{result['rag']}\n\nFinal combined report:\n{result['final']}",
        chart_buffer=None,  # ❌ NO GRAPH
        metrics_df=result["metrics"],
    )

    st.download_button(
        "Download Hybrid PDF Report",
        data=pdf,
        file_name="hybrid_healthcare_report.pdf",
        mime="application/pdf",
    )


def main():
    st.set_page_config(page_title="Diabetes and Hypertension AI Analytics", layout="wide")
    ensure_database()

    st.title("Diabetes and Hypertension AI Analytics System")
    st.write(
        "Ask healthcare questions in natural language. The app can generate SQL, show tabular data, draw graphs, "
        "answer medical knowledge questions with RAG, and export PDF reports."
    )

    tab_structured, tab_unstructured, tab_hybrid = st.tabs(
        ["Structured", "Unstructured", "Hybrid"]
    )

    with tab_structured:
        render_structured_tab()

    with tab_unstructured:
        render_unstructured_tab()

    with tab_hybrid:
        render_hybrid_tab()


if __name__ == "__main__":
    main()
