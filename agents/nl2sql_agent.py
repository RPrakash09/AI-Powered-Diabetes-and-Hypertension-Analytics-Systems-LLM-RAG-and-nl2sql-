import sqlite3
import re
from utils.llm import generate_text

DB_PATH = "database/healthcare.db"

SCHEMA = """
Table: patients
Columns:
gender, age, hypertension, heart_disease, smoking_history,
bmi, HbA1c_level, blood_glucose_level, diabetes
"""

# -----------------------------
# 🔥 GENERATE SQL
# -----------------------------
def generate_sql(query):

    q = query.lower()

    # 🔥 HANDLE RISK / CHANCE QUERY
    if "chance" in q or "risk" in q:
        return """
SELECT age, COUNT(*) as total, SUM(diabetes) as diabetic_cases
FROM patients
GROUP BY age
ORDER BY diabetic_cases DESC
"""

    prompt = f"""
You are an expert SQL generator.

ONLY return SQL query.

STRICT:
- Start with SELECT
- Use ONLY patients table
- No explanation
- No extra text
- No math (*, +, -, /)

Schema:
{SCHEMA}

Query:
{query}
"""

    response = generate_text(prompt)

    # Extract SQL
    match = re.search(r"(SELECT .* FROM patients.*)", response, re.IGNORECASE)

    if match:
        return match.group(1)

    return "SELECT * FROM patients"


# -----------------------------
# 🔥 CLEAN SQL (SMART FIX)
# -----------------------------
def clean_sql(sql, query):

    # ❌ Reject non-SQL
    if not sql.lower().startswith("select"):
        sql = "SELECT * FROM patients"

    sql = sql.strip().rstrip(";")

    # -----------------------------
    # ✅ FIX BROKEN SYNTAX
    # -----------------------------
    if sql.count("(") != sql.count(")"):
        sql = sql.replace(")", "")

    sql = sql.replace("+", "")
    sql = sql.replace("-", "")
    sql = sql.replace("/", "")

    # -----------------------------
    # ✅ VALUE MAPPING
    # -----------------------------
    sql = sql.replace("= 'female'", "= 'Female'")
    sql = sql.replace("= 'male'", "= 'Male'")
    sql = sql.replace("= female", "= 'Female'")
    sql = sql.replace("= male", "= 'Male'")

    sql = sql.replace("= TRUE", "= 1")
    sql = sql.replace("= FALSE", "= 0")
    sql = sql.replace("= 'yes'", "= 1")
    sql = sql.replace("= 'no'", "= 0")

    # -----------------------------
    # ✅ REMOVE BAD FILTERS
    # -----------------------------
    bad_filters = ["heart_disease", "smoking_history", "bmi is not null"]

    for bf in bad_filters:
        if bf in sql.lower() and bf not in query.lower():
            sql = "SELECT * FROM patients"

    # -----------------------------
    # 🔥 RECOVER CONDITIONS (MAIN FIX)
    # -----------------------------
    q = query.lower()
    conditions = []

    # Age condition
    if "between" in q and "age" in q:
        nums = re.findall(r"\d+", q)
        if len(nums) >= 2:
            conditions.append(f"age BETWEEN {nums[0]} AND {nums[1]}")

    # Gender
    if "male" in q:
        conditions.append("gender = 'Male'")
    elif "female" in q:
        conditions.append("gender = 'Female'")

    # Diabetes
    if "diabetes" in q:
        conditions.append("diabetes = 1")

    # If WHERE missing → rebuild
    if "where" not in sql.lower() and conditions:
        sql = "SELECT * FROM patients WHERE " + " AND ".join(conditions)

    # -----------------------------
    # ✅ ADD LIMIT
    # -----------------------------
    if not any(k in sql.lower() for k in ["count(", "max(", "min(", "avg(", "sum("]):
        if "limit" not in sql.lower():
            sql += " LIMIT 100"

    return sql


# -----------------------------
# 🔥 EXECUTE SQL
# -----------------------------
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