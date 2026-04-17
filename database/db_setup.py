import sqlite3
import pandas as pd
import os

def create_database():

    os.makedirs("database", exist_ok=True)

    conn = sqlite3.connect("database/healthcare.db")

    df = pd.read_csv("data/structured/diabetes_prediction_dataset.csv")

    # IMPORTANT: table name = patients
    df.to_sql("patients", conn, if_exists="replace", index=False)

    conn.commit()
    conn.close()

    print("✅ Database created successfully!")

if __name__ == "__main__":
    create_database()