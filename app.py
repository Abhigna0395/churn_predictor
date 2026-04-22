import json
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

from model.train_model import DASHBOARD_PATH, MODEL_PATH, main as train_model_main

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent


def ensure_artifacts_exist() -> None:
    """Train model artifacts on first run if they are missing."""
    if not MODEL_PATH.exists() or not DASHBOARD_PATH.exists():
        train_model_main()


def load_model_artifact() -> dict:
    ensure_artifacts_exist()
    with open(MODEL_PATH, "rb") as f:
        artifact = pickle.load(f)
    return artifact


def load_dashboard_data() -> dict:
    ensure_artifacts_exist()
    with open(DASHBOARD_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_yes_no(value: str, fallback: str = "No") -> str:
    if value is None:
        return fallback
    value = str(value).strip().lower()
    return "Yes" if value in {"yes", "y", "true", "1"} else "No"


def build_input_frame(payload: dict, feature_columns: list[str]) -> pd.DataFrame:
    """Create a one-row DataFrame aligned to training features."""
    raw = {
        "tenure": int(float(payload.get("tenure", 12))),
        "MonthlyCharges": float(payload.get("monthly_charges", 70.0)),
        "TotalCharges": float(payload.get("total_charges", -1)),
        "Contract": payload.get("contract", "Month-to-month"),
        "PaymentMethod": payload.get("payment_method", "Electronic check"),
        "InternetService": payload.get("internet_service", "Fiber optic"),
        "PaperlessBilling": normalize_yes_no(payload.get("paperless_billing", "Yes")),
        "SeniorCitizen": normalize_yes_no(payload.get("senior_citizen", "No")),
        "Partner": normalize_yes_no(payload.get("partner", "No")),
        "Dependents": normalize_yes_no(payload.get("dependents", "No")),
    }

    if raw["TotalCharges"] < 0:
        raw["TotalCharges"] = raw["tenure"] * raw["MonthlyCharges"]

    frame = pd.DataFrame([raw])
    return frame[feature_columns]


def run_prediction(payload: dict) -> dict:
    artifact = load_model_artifact()
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]

    input_frame = build_input_frame(payload, feature_columns)

    prediction_int = int(pipeline.predict(input_frame)[0])
    probability = float(pipeline.predict_proba(input_frame)[0][1])

    label = "Churn Risk" if prediction_int == 1 else "No Churn"

    return {
        "prediction": label,
        "probability": round(probability * 100, 2),
        "model": artifact.get("model_name", "Unknown"),
        "input": input_frame.to_dict(orient="records")[0],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    result = None
    error = None

    if request.method == "POST":
        try:
            result = run_prediction(request.form.to_dict())
        except Exception as exc:
            error = str(exc)

    return render_template("predict.html", result=result, error=error)


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        payload = request.get_json(silent=True) or request.form.to_dict()
        result = run_prediction(payload)
        return jsonify({"success": True, "result": result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/dashboard-data", methods=["GET"])
def api_dashboard_data():
    try:
        data = load_dashboard_data()
        return jsonify({"success": True, "data": data})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/bulk_predict", methods=["POST"])
def api_bulk_predict():
    """Optional bonus endpoint: CSV upload for batch predictions."""
    try:
        file = request.files.get("file")
        if file is None:
            return jsonify({"success": False, "error": "No file uploaded."}), 400

        artifact = load_model_artifact()
        pipeline = artifact["pipeline"]
        feature_columns = artifact["feature_columns"]

        df = pd.read_csv(file)

        for col in feature_columns:
            if col not in df.columns:
                if col == "TotalCharges" and {"tenure", "MonthlyCharges"}.issubset(set(df.columns)):
                    df[col] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0) * pd.to_numeric(
                        df["MonthlyCharges"], errors="coerce"
                    ).fillna(0)
                else:
                    return jsonify({"success": False, "error": f"Missing column: {col}"}), 400

        x = df[feature_columns].copy()

        for yn_col in ["PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"]:
            x[yn_col] = x[yn_col].apply(normalize_yes_no)

        pred = pipeline.predict(x)
        prob = pipeline.predict_proba(x)[:, 1]

        output = df.copy()
        output["Prediction"] = ["Churn Risk" if p == 1 else "No Churn" for p in pred]
        output["ChurnProbability"] = (prob * 100).round(2)

        return jsonify(
            {
                "success": True,
                "rows": len(output),
                "preview": output.head(50).to_dict(orient="records"),
            }
        )
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


if __name__ == "__main__":
    ensure_artifacts_exist()
    app.run(debug=True)
