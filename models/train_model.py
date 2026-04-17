import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
path = "data/structured/diabetes_prediction_dataset.csv"

if not os.path.exists(path):
    raise Exception("❌ Dataset not found")

print("✅ Loading dataset...")
df = pd.read_csv(path)

# 🔥 DO NOT DROP EVERYTHING
df = df.dropna()

# ✅ Encode ONLY categorical columns
categorical_cols = df.select_dtypes(include=["object"]).columns

for col in categorical_cols:
    df[col] = df[col].astype("category").cat.codes

# Target check
if "diabetes" not in df.columns:
    raise Exception("❌ 'diabetes' column missing")

X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# 🔍 Debug check
print("✅ Rows:", len(df))
print("🔍 Data types:\n", X.dtypes)

# 🚨 Safety check
if len(df) == 0:
    raise Exception("❌ Dataset became empty. Check preprocessing.")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
os.makedirs("models", exist_ok=True)

with open("models/diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved successfully!")