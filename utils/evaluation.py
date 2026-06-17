import time
import re

import pandas as pd


METRIC_DETAILS = {
    "Accuracy": "Overall correctness",
    "Precision": "Reduces false results",
    "Recall": "Finds relevant results",
    "F1 Score": "Balanced evaluation",
    "SQL Accuracy": "NL2SQL correctness",
    "Precision@K": "RAG quality",
    "Response Time": "System efficiency",
}


def start_timer():
    return time.perf_counter()


def elapsed_seconds(start):
    return round(time.perf_counter() - start, 3)


def _metric_row(metric, value, note):
    return {
        "Metric": metric,
        "Why Important": METRIC_DETAILS[metric],
        "Result": value,
        "How Calculated": note,
    }


def _percentage(value):
    return f"{round(max(0.0, min(value, 1.0)) * 100, 2)}%"


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "give",
    "in",
    "is",
    "me",
    "of",
    "on",
    "only",
    "or",
    "show",
    "tell",
    "the",
    "to",
    "what",
    "which",
    "with",
}


COLUMN_TERMS = {
    "gender": {"gender", "male", "female", "men", "women"},
    "age": {"age", "old", "young", "adult", "child"},
    "hypertension": {"hypertension", "blood pressure", "bp"},
    "heart_disease": {"heart", "cardiac", "disease"},
    "smoking_history": {"smoking", "smoker", "smoke", "tobacco"},
    "bmi": {"bmi", "body mass", "weight", "obese", "obesity"},
    "HbA1c_level": {"hba1c", "a1c", "hemoglobin"},
    "blood_glucose_level": {"glucose", "sugar", "blood glucose"},
    "diabetes": {"diabetes", "diabetic"},
}


RAG_TERM_SYNONYMS = {
    "cause": {"cause", "causes", "reason", "reasons"},
    "diabetes": {"diabetes", "diabetic"},
    "glucose": {"glucose", "sugar", "blood", "glycemic"},
    "prevention": {"prevent", "prevention", "reduce", "healthy", "activity", "food", "monitoring"},
    "complication": {"complication", "complications", "damage", "heart", "kidney", "eye", "nerve"},
    "hypertension": {"hypertension", "pressure", "bp"},
    "obesity": {"obesity", "obese", "weight", "bmi"},
    "age": {"age", "older", "adult"},
}


AGGREGATE_TERMS = {
    "average": {"average", "avg", "mean"},
    "count": {"count", "number", "many", "total"},
    "minimum": {"minimum", "lowest", "min"},
    "maximum": {"maximum", "highest", "max"},
    "rate": {"rate", "percentage", "prevalence"},
}


def _query_terms(query):
    raw_terms = {
        token
        for token in re.findall(r"[a-zA-Z0-9_]+", str(query or "").lower())
        if len(token) > 2 and token not in STOPWORDS
    }
    return _expand_terms(raw_terms)


def _expand_terms(terms):
    expanded = set(terms)
    for canonical, synonyms in RAG_TERM_SYNONYMS.items():
        if terms & synonyms:
            expanded.add(canonical)
            expanded.update(synonyms)
    return expanded


def _canonical_rag_terms(text):
    normalized_text = str(text or "").lower()
    raw_terms = {
        token
        for token in re.findall(r"[a-zA-Z0-9_]+", normalized_text)
        if len(token) > 2 and token not in STOPWORDS
    }
    canonical = set()
    for concept, synonyms in RAG_TERM_SYNONYMS.items():
        if raw_terms & synonyms:
            canonical.add(concept)
    if re.search(r"\brisk\s+factors?\b|\bfactors?\s+increase\b|\bincrease\s+the\s+(likelihood|chance)\b", normalized_text):
        canonical.add("cause")
    return canonical | raw_terms


def _is_diabetes_cause_match(query, text):
    query_terms = _canonical_rag_terms(query)
    if not {"diabetes", "cause"}.issubset(query_terms):
        return True

    text = str(text or "").lower()
    patterns = [
        r"\bcause[s]?\s+of\s+(type\s+\d\s+)?diabetes\b",
        r"\bdiabetes\s+occurs\s+when\b",
        r"\brisk\s+factors?\s+.*\bdiabetes\b",
        r"\bfactors?\s+increase\s+.*\bdeveloping\s+(type\s+\d\s+)?diabetes\b",
        r"\brisk\s+of\s+developing\s+(type\s+\d\s+)?diabetes\b",
        r"\blikelihood\s+of\s+developing\s+(type\s+\d\s+)?diabetes\b",
    ]
    return any(re.search(pattern, text, flags=re.DOTALL) for pattern in patterns)


def _requested_columns(query):
    query_text = str(query or "").lower()
    requested = set()
    for column, terms in COLUMN_TERMS.items():
        if any(term in query_text for term in terms):
            requested.add(column)
    return requested


def _requested_aggregates(query):
    query_terms = _query_terms(query)
    requested = set()
    for aggregate, terms in AGGREGATE_TERMS.items():
        if query_terms & terms:
            requested.add(aggregate)
    return requested


def _concepts_from_text(text):
    text = str(text or "").lower()
    concepts = set()
    for column, terms in COLUMN_TERMS.items():
        column_terms = {column.lower(), column.lower().replace("_", " ")}
        if any(term in text for term in terms | column_terms):
            concepts.add(column)
    for aggregate, terms in AGGREGATE_TERMS.items():
        if any(term in text for term in terms):
            concepts.add(aggregate)
    return concepts


def _sql_clause(sql, start_keyword, end_keywords):
    sql_text = str(sql or "")
    pattern = rf"\b{start_keyword}\b(.*?)(?=" + "|".join(rf"\b{kw}\b" for kw in end_keywords) + r"|$)"
    match = re.search(pattern, sql_text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else ""


def _sql_answer_concepts(sql):
    select_clause = _sql_clause(sql, "select", ["from"])
    concepts = _concepts_from_text(select_clause)

    if re.search(r"\bselect\s+\*", str(sql or ""), flags=re.IGNORECASE):
        concepts.update(COLUMN_TERMS)

    return concepts


def _sql_constraint_concepts(sql):
    concepts = set()
    for keyword, ends in [
        ("where", ["group by", "order by", "limit"]),
        ("group by", ["order by", "limit"]),
        ("order by", ["limit"]),
    ]:
        concepts.update(_concepts_from_text(_sql_clause(sql, keyword, ends)))
    return concepts


def _returned_columns(df, sql):
    columns = set()
    if df is not None and not df.empty:
        for col in df.columns:
            columns.update(_concepts_from_text(col))

    columns.update(_sql_answer_concepts(sql))
    return columns


def _structured_scores(query, df, sql, sql_error):
    has_rows = df is not None and not df.empty
    sql_success = bool(sql) and not sql_error
    requested = _requested_columns(query) | _requested_aggregates(query)
    answer_concepts = _returned_columns(df, sql)
    sql_concepts = answer_concepts | _sql_constraint_concepts(sql)

    if requested:
        matched = requested & sql_concepts
        answer_requested = requested & answer_concepts
        unexpected_answers = answer_concepts - requested
        precision_denominator = len(answer_requested) + len(unexpected_answers)
        precision = len(answer_requested) / precision_denominator if precision_denominator else 0.0
        recall = len(matched) / len(requested)
        column_match = recall
    else:
        matched = set()
        precision = 1.0 if sql_success and has_rows else 0.0
        recall = 1.0 if sql_success and has_rows else 0.0
        column_match = 0.5 if has_rows else 0.0

    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    execution = 1.0 if sql_success else 0.0
    result_quality = 1.0 if has_rows else 0.0
    accuracy = (
        (0.25 * execution)
        + (0.20 * result_quality)
        + (0.30 * column_match)
        + (0.25 * precision)
    )

    if not sql_success:
        accuracy = 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "sql_accuracy": 0.0 if not sql_success else (0.40 * execution) + (0.35 * recall) + (0.25 * precision),
        "requested": requested,
        "returned": answer_concepts,
        "matched": matched,
        "has_rows": has_rows,
    }


def _retrieval_precision(query, retrieved_texts, retrieved_count, requested_k):
    texts = retrieved_texts or []
    query_terms = _canonical_rag_terms(query)

    if not texts or not query_terms:
        return None, "No query terms or retrieved text were available for relevance scoring."

    relevant = 0
    for text in texts:
        text_terms = _canonical_rag_terms(text)
        overlap = query_terms & text_terms
        overlap_ratio = len(overlap) / max(len(query_terms), 1)
        needs_cause = "cause" in query_terms
        has_required_intent = (not needs_cause or "cause" in text_terms) and _is_diabetes_cause_match(query, text)
        if has_required_intent and (overlap_ratio >= 0.25 or len(overlap) >= 2):
            relevant += 1

    denominator = min(retrieved_count or len(texts) or requested_k, len(texts) or requested_k or 0)
    if not denominator:
        return None, "No retrieval count was returned."

    value = relevant / denominator
    note = f"{relevant} of {denominator} retrieved chunks matched the query terms."
    return value, note


def build_evaluation_metrics(
    mode,
    response_time,
    query=None,
    df=None,
    sql=None,
    sql_error=None,
    retrieved_count=None,
    requested_k=None,
    retrieved_texts=None,
):
    rows = []
    precision_at_k = None
    retrieval_note = None
    if mode in {"unstructured", "hybrid"}:
        precision_at_k, retrieval_note = _retrieval_precision(query, retrieved_texts, retrieved_count, requested_k)

    if mode in {"structured", "hybrid"}:
        scores = _structured_scores(query, df, sql, sql_error)
        rows.extend(
            [
                _metric_row(
                    "Accuracy",
                    _percentage(scores["accuracy"]),
                    "Weighted score from SQL execution, non-empty result, requested-column recall, and column precision.",
                ),
                _metric_row(
                    "Precision",
                    _percentage(scores["precision"]),
                    "Requested answer concepts divided by all answer concepts returned by the SQL/result.",
                ),
                _metric_row(
                    "Recall",
                    _percentage(scores["recall"]),
                    "Requested query concepts found in selected SQL expressions, filters, groups, or result columns.",
                ),
                _metric_row(
                    "F1 Score",
                    _percentage(scores["f1"]),
                    "Harmonic mean of the query-column precision and recall scores.",
                ),
                _metric_row(
                    "SQL Accuracy",
                    _percentage(scores["sql_accuracy"]),
                    "SQL execution plus alignment between requested concepts and selected result columns.",
                ),
            ]
        )
    else:
        answer_accuracy = _percentage(precision_at_k) if precision_at_k is not None else "Needs expected answer"
        answer_accuracy_note = (
            "Estimated from retrieval support because no human reference answer is available."
            if precision_at_k is not None
            else "Generated answer correctness requires a reference answer."
        )
        rows.extend(
            [
                _metric_row(
                    "Accuracy",
                    answer_accuracy,
                    answer_accuracy_note,
                ),
                _metric_row(
                    "Precision",
                    "Needs relevance labels",
                    "False medical claims cannot be counted without labeled answer facts.",
                ),
                _metric_row(
                    "Recall",
                    "Needs relevance labels",
                    "Missing relevant facts cannot be counted without labeled answer facts.",
                ),
                _metric_row(
                    "F1 Score",
                    "Needs relevance labels",
                    "Requires precision and recall from a labeled answer set.",
                ),
                _metric_row(
                    "SQL Accuracy",
                    "Not applicable",
                    "This query mode does not generate SQL.",
                ),
            ]
        )

    if mode in {"unstructured", "hybrid"}:
        note = retrieval_note
        if precision_at_k is not None:
            value = _percentage(precision_at_k)
        else:
            value = "Not available"
    else:
        value = "Not applicable"
        note = "This query mode does not use RAG retrieval."

    rows.append(_metric_row("Precision@K", value, note))
    rows.append(_metric_row("Response Time", f"{response_time:.3f} sec", "Measured for this query run."))

    return pd.DataFrame(rows)
