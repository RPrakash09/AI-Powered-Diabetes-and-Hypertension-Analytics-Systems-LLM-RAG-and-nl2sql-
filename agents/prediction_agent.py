import pickle
import os
from utils.llm import generate_text

model_path = "models/diabetes_model.pkl"

# ✅ Safe loading
if not os.path.exists(model_path):
    raise Exception("❌ Model not found. Run train_model.py first.")

if os.path.getsize(model_path) == 0:
    raise Exception("❌ Model file is empty. Retrain model.")

with open(model_path, "rb") as f:
    model = pickle.load(f)


def predict_and_explain(data):

    pred = model.predict([data])[0]

    prompt = f"""
    Patient Data: {data}
    Prediction: {pred}

    Explain health risk clearly.
    """

    explanation = generate_text(prompt)

    return pred, explanation