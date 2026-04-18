import re
import sqlite3

from utils.llm import generate_text


DB_PATH = "database/healthcare.db"
TABLE_NAME = "patients"

SCHEMA = """
Table: patients
Columns:
- gender TEXT: Female, Male, Other
- age REAL
- hypertension INTEGER: 0 or 1
- heart_disease INTEGER: 0 or 1
- smoking_history TEXT
- bmi REAL
- HbA1c_level REAL
- blood_glucose_level INTEGER
- diabetes INTEGER: 0 or 1
"""

ALLOWED_COLUMNS = {
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "diabetes",
}

METRIC_MAP = {
    "glucose": "blood_glucose_level",
    "blood glucose": "blood_glucose_level",
    "sugar": "blood_glucose_level",
    "hba1c": "HbA1c_level",
    "a1c": "HbA1c_level",
    "bmi": "bmi",
    "age": "age",
    "hypertension": "hypertension",
    "heart disease": "heart_disease",
    "diabetes": "diabetes",
}


def _contains_word(text, word):
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def _metric_from_query(q):
    q = q.lower()

    # 🔥 PRIORITY RULES (IMPORTANT)
    if "average bmi" in q or "mean bmi" in q:
        return "bmi"

    if "average glucose" in q or "mean glucose" in q:
        return "blood_glucose_level"

    # 🔥 GENERAL DETECTION
    if "bmi" in q:
        return "bmi"

    if "glucose" in q or "sugar" in q:
        return "blood_glucose_level"

    if "hba1c" in q or "a1c" in q:
        return "HbA1c_level"

    if "age" in q:
        return "age"

    return None


# 🔥 UPDATED CONDITIONS FUNCTION
def _conditions_from_query(q):
    conditions = []

    # ✅ Gender
    if _contains_word(q, "female") or "women" in q:
        conditions.append("gender = 'Female'")
    elif _contains_word(q, "male") or "men" in q:
        conditions.append("gender = 'Male'")

    # ✅ Diabetes
    if "diabetic" in q or "with diabetes" in q or "diabetes patients" in q:
        conditions.append("diabetes = 1")
    elif "non diabetic" in q or "without diabetes" in q or "no diabetes" in q:
        conditions.append("diabetes = 0")

    # ✅ Hypertension
    if "hypertension" in q or "high blood pressure" in q:
        conditions.append("hypertension = 1")

    # ✅ Heart disease
    if "heart disease" in q:
        conditions.append("heart_disease = 1")

    # ✅ Age filters
    between_age = re.search(r"age\s+between\s+(\d+)\s+and\s+(\d+)", q)
    if between_age:
        conditions.append(f"age BETWEEN {between_age.group(1)} AND {between_age.group(2)}")

    older_than = re.search(r"(older than|above|over)\s+(\d+)", q)
    if older_than and "age" in q:
        conditions.append(f"age > {older_than.group(2)}")

    younger_than = re.search(r"(younger than|below|under)\s+(\d+)", q)
    if younger_than and "age" in q:
        conditions.append(f"age < {younger_than.group(2)}")

    # 🔥 NEW: BMI CONDITIONS
    if "high bmi" in q or "obese" in q:
        conditions.append("bmi > 40")

    if "low bmi" in q or "underweight" in q:
        conditions.append("bmi < 18.5")

    # 🔥 NEW: GLUCOSE CONDITIONS
    if "high glucose" in q or "high sugar" in q:
        conditions.append("blood_glucose_level > 140")

    if "low glucose" in q:
        conditions.append("blood_glucose_level < 70")

    # 🔥 NEW: HbA1c CONDITIONS
    if "high hba1c" in q:
        conditions.append("HbA1c_level > 6.5")

    return conditions


def _where_clause(conditions):
    return " WHERE " + " AND ".join(conditions) if conditions else ""


def _rule_based_sql(query):
    q = query.lower()
    conditions = _conditions_from_query(q)
    where = _where_clause(conditions)
    metric = _metric_from_query(q)

    wants_average = any(word in q for word in ["average", "avg", "mean"])
    wants_count = any(word in q for word in ["count", "number of", "how many", "total"])
    wants_max = any(word in q for word in ["maximum", "highest", "max"])
    wants_min = any(word in q for word in ["minimum", "lowest", "min"])
    by_gender = "by gender" in q or "gender wise" in q or "male/female" in q
    by_age = "by age" in q or "age wise" in q or "each age" in q

    if wants_average and metric:
        if by_gender or ("male" not in q and "female" not in q and "gender" in q):
            return (
                f"SELECT gender, ROUND(AVG({metric}), 2) AS average_{metric} "
                f"FROM {TABLE_NAME}{where} GROUP BY gender ORDER BY gender"
            )
        if by_age:
            return (
                f"SELECT age, ROUND(AVG({metric}), 2) AS average_{metric} "
                f"FROM {TABLE_NAME}{where} GROUP BY age ORDER BY age"
            )
        return f"SELECT ROUND(AVG({metric}), 2) AS average_{metric} FROM {TABLE_NAME}{where}"

    if wants_count:
        if by_gender or "gender" in q:
            return (
                f"SELECT gender, COUNT(*) AS patient_count "
                f"FROM {TABLE_NAME}{where} GROUP BY gender ORDER BY patient_count DESC"
            )
        if by_age:
            return (
                f"SELECT age, COUNT(*) AS patient_count "
                f"FROM {TABLE_NAME}{where} GROUP BY age ORDER BY age"
            )
        return f"SELECT COUNT(*) AS patient_count FROM {TABLE_NAME}{where}"

    if wants_max and metric:
        return f"SELECT MAX({metric}) AS max_{metric} FROM {TABLE_NAME}{where}"

    if wants_min and metric:
        return f"SELECT MIN({metric}) AS min_{metric} FROM {TABLE_NAME}{where}"

    if "diabetes rate" in q or "diabetes percentage" in q or "prevalence" in q:
        group = "gender" if ("gender" in q or by_gender) else None
        if group:
            return (
                "SELECT gender, COUNT(*) AS total_patients, "
                "SUM(diabetes) AS diabetic_patients, "
                "ROUND(100.0 * SUM(diabetes) / COUNT(*), 2) AS diabetes_percentage "
                f"FROM {TABLE_NAME}{where} GROUP BY gender ORDER BY diabetes_percentage DESC"
            )
        return (
            "SELECT COUNT(*) AS total_patients, SUM(diabetes) AS diabetic_patients, "
            f"ROUND(100.0 * SUM(diabetes) / COUNT(*), 2) AS diabetes_percentage FROM {TABLE_NAME}{where}"
        )

    # 🔥 IMPORTANT: fallback for filtered queries
    if "show" in q or "list" in q or "display" in q or conditions:
        return f"SELECT * FROM {TABLE_NAME}{where} LIMIT 100"

    return None


def generate_sql(query):
    rule_sql = _rule_based_sql(query)
    if rule_sql:
        return rule_sql

    prompt = f"""
You are an expert SQLite SQL generator for a healthcare analytics app.

Return only one SELECT query. Use only the patients table. Do not explain.
Use SQLite syntax and these exact column names.

{SCHEMA}

User question:
{query}
"""

    response = generate_text(prompt)
    match = re.search(r"(SELECT\s+.*?)(?:;|\Z)", response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()

    return "SELECT * FROM patients LIMIT 100"


def clean_sql(sql, query=""):
    sql = (sql or "").strip().rstrip(";")
    sql = re.sub(r"```sql|```", "", sql, flags=re.IGNORECASE).strip()

    if not sql.lower().startswith("select"):
        sql = "SELECT * FROM patients LIMIT 100"

    lower_sql = sql.lower()
    blocked = ["insert ", "update ", "delete ", "drop ", "alter ", "create ", "attach ", "pragma "]
    if any(word in lower_sql for word in blocked):
        return "SELECT * FROM patients LIMIT 100"

    if re.search(r"\bfrom\s+(?!patients\b)\w+", lower_sql):
        return "SELECT * FROM patients LIMIT 100"

    sql = re.sub(r"=\s*'female'", "= 'Female'", sql, flags=re.IGNORECASE)
    sql = re.sub(r"=\s*'male'", "= 'Male'", sql, flags=re.IGNORECASE)

    if "from patients" not in lower_sql:
        sql = "SELECT * FROM patients LIMIT 100"

    if not any(fn in sql.lower() for fn in ["count(", "avg(", "sum(", "min(", "max("]):
        if "limit" not in sql.lower():
            sql += " LIMIT 100"

    return sql


def execute_sql(sql_query):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        cursor.execute(sql_query)
        result = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        return result, columns
    except Exception as e:
        return f"SQL Error: {str(e)}", []
    finally:
        conn.close()