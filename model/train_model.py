import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "model"

DATA_PATH = DATA_DIR / "telco_churn.csv"
MODEL_PATH = MODEL_DIR / "churn_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
DASHBOARD_PATH = MODEL_DIR / "dashboard_data.json"

TARGET_COLUMN = "Churn"
RANDOM_STATE = 42


FEATURE_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "PaperlessBilling",
    "SeniorCitizen",
    "Partner",
    "Dependents",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "Contract",
    "PaymentMethod",
    "InternetService",
    "PaperlessBilling",
    "SeniorCitizen",
    "Partner",
    "Dependents",
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_telco_data(rows: int = 1800) -> pd.DataFrame:
    """Generate a realistic Telco-like churn dataset for local testing/demo."""
    rng = np.random.default_rng(RANDOM_STATE)

    tenure = rng.integers(1, 73, size=rows)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=rows,
        p=[0.56, 0.24, 0.20],
    )
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=rows,
        p=[0.35, 0.21, 0.22, 0.22],
    )
    internet_service = rng.choice(["Fiber optic", "DSL", "No"], size=rows, p=[0.47, 0.41, 0.12])
    paperless_billing = rng.choice(["Yes", "No"], size=rows, p=[0.60, 0.40])
    senior_citizen = rng.choice(["Yes", "No"], size=rows, p=[0.16, 0.84])
    partner = rng.choice(["Yes", "No"], size=rows, p=[0.49, 0.51])
    dependents = rng.choice(["Yes", "No"], size=rows, p=[0.29, 0.71])

    contract_fee = np.select(
        [contract == "Month-to-month", contract == "One year", contract == "Two year"],
        [7.5, -5.5, -10.0],
    )
    internet_fee = np.select(
        [internet_service == "Fiber optic", internet_service == "DSL", internet_service == "No"],
        [24.0, 11.0, -6.0],
    )

    monthly_charges = (
        25
        + 0.45 * tenure
        + contract_fee
        + internet_fee
        + 4.5 * (paperless_billing == "Yes").astype(float)
        + 3.0 * (senior_citizen == "Yes").astype(float)
        + rng.normal(0, 6, size=rows)
    )
    monthly_charges = np.clip(monthly_charges, 18, 130)

    total_charges = tenure * monthly_charges + rng.normal(0, 30, size=rows)
    total_charges = np.clip(total_charges, 20, None)

    # Churn signal designed to mimic common telecom churn drivers.
    score = (
        1.5 * (contract == "Month-to-month").astype(float)
        + 0.9 * (payment_method == "Electronic check").astype(float)
        + 0.8 * (internet_service == "Fiber optic").astype(float)
        + 0.6 * (paperless_billing == "Yes").astype(float)
        + 0.4 * (senior_citizen == "Yes").astype(float)
        - 0.05 * tenure
        - 0.005 * (monthly_charges - 70)
        - 0.4 * (partner == "Yes").astype(float)
        - 0.55 * (dependents == "Yes").astype(float)
        + rng.normal(0, 0.6, size=rows)
    )

    churn_probability = _sigmoid(score)
    churn = np.where(rng.random(rows) < churn_probability, "Yes", "No")

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": np.round(monthly_charges, 2),
            "TotalCharges": np.round(total_charges, 2),
            "Contract": contract,
            "PaymentMethod": payment_method,
            "InternetService": internet_service,
            "PaperlessBilling": paperless_billing,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "Churn": churn,
        }
    )

    # Inject a few missing values to exercise imputation logic.
    for column in ["MonthlyCharges", "TotalCharges", "PaymentMethod"]:
        idx = rng.choice(df.index, size=max(5, rows // 80), replace=False)
        df.loc[idx, column] = np.nan

    return df


def load_dataset(data_path: Path) -> pd.DataFrame:
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df = generate_synthetic_telco_data(rows=1800)
        df.to_csv(data_path, index=False)

    missing_columns = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset missing required columns: {missing_columns}")

    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(model_pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model_pipeline.predict(x_test)
    y_prob = model_pipeline.predict_proba(x_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "roc_curve": {
            "fpr": np.round(fpr, 4).tolist(),
            "tpr": np.round(tpr, 4).tolist(),
        },
    }
    return metrics


def get_feature_importance(model_pipeline: Pipeline, feature_names: list[str]) -> list[dict]:
    model = model_pipeline.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_[0])
    else:
        importance = np.zeros(len(feature_names))

    pairs = sorted(zip(feature_names, importance), key=lambda x: x[1], reverse=True)[:10]
    return [{"feature": name, "importance": float(value)} for name, value in pairs]


def build_dashboard_data(df: pd.DataFrame, target_binary: pd.Series, feature_importance: list[dict]) -> dict:
    churn_counts = target_binary.value_counts().to_dict()

    line_df = pd.DataFrame(
        {
            "MonthlyCharges": pd.to_numeric(df["MonthlyCharges"], errors="coerce"),
            "Churn": target_binary,
        }
    ).dropna()

    # Build line data as churn rate by monthly charge buckets.
    line_df["bucket"] = pd.cut(line_df["MonthlyCharges"], bins=8)
    churn_rate = line_df.groupby("bucket", observed=True)["Churn"].mean().reset_index()

    monthly_churn_data = {
        "labels": [str(interval) for interval in churn_rate["bucket"]],
        "values": np.round(churn_rate["Churn"], 3).tolist(),
    }

    return {
        "churn_distribution": {
            "labels": ["No Churn", "Churn"],
            "values": [int(churn_counts.get(0, 0)), int(churn_counts.get(1, 0))],
        },
        "feature_importance": feature_importance,
        "monthly_charges_vs_churn": monthly_churn_data,
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"yes": 1, "no": 0})
    df = df.dropna(subset=[TARGET_COLUMN])

    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor()

    candidate_models = {
        "LogisticRegression": LogisticRegression(max_iter=1200, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=320,
            max_depth=10,
            min_samples_split=6,
            random_state=RANDOM_STATE,
        ),
    }

    evaluation_results = {}
    trained_pipelines = {}

    for model_name, estimator in candidate_models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipeline.fit(x_train, y_train)
        metrics = evaluate_model(pipeline, x_test, y_test)

        evaluation_results[model_name] = metrics
        trained_pipelines[model_name] = pipeline

    best_model_name = max(evaluation_results, key=lambda name: evaluation_results[name]["roc_auc"])
    best_pipeline = trained_pipelines[best_model_name]

    transformed_feature_names = (
        best_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
        .tolist()
    )
    feature_importance = get_feature_importance(best_pipeline, transformed_feature_names)

    artifact = {
        "model_name": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "pipeline": best_pipeline,
        "class_mapping": {0: "No Churn", 1: "Churn"},
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)

    metrics_bundle = {
        "best_model": best_model_name,
        "all_models": evaluation_results,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_bundle, f, indent=2)

    dashboard_data = build_dashboard_data(df, y, feature_importance)
    dashboard_data["model_metrics"] = metrics_bundle

    with open(DASHBOARD_PATH, "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, indent=2)

    print(f"Training complete. Best model: {best_model_name}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Dashboard data saved to: {DASHBOARD_PATH}")


if __name__ == "__main__":
    main()
