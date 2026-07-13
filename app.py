from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
MODEL_PATH = "models/loan_model.joblib"
SCALER_PATH = "models/scaler.joblib"

if not os.path.exists(MODEL_PATH):
    print("Model file not found!")
    print("Run train.py first.")
    exit()

if not os.path.exists(SCALER_PATH):
    print("Scaler file not found!")
    print("Run train.py first.")
    exit()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        features = np.array([[
            int(data["dependents"]),
            int(data["education"]),
            int(data["self_employed"]),
            float(data["income"]),
            float(data["loan_amount"]),
            int(data["loan_term"]),
            int(data["cibil_score"]),
            float(data["residential_assets"]),
            float(data["commercial_assets"]),
            float(data["luxury_assets"]),
            float(data["bank_assets"])
        ]])

        features = scaler.transform(features)

        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        approved = prediction == 0

        return jsonify({
            "approved": bool(approved),
            "approval_probability": round(float(probability[0]) * 100, 2),
            "rejection_probability": round(float(probability[1]) * 100, 2)
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(debug=True)