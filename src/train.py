"""Train, evaluate, and save the best churn classification pipeline."""
import json
from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.data import load_or_create_data

ROOT = Path(__file__).resolve().parents[1]
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add transparent features available at prediction time."""
    df = df.copy()
    df["avg_monthly_spend"] = df["total_charges"] / df["tenure_months"].clip(lower=1)
    df["is_month_to_month"] = (df["contract"] == "Month-to-month").astype(int)
    df["support_usage"] = df["num_support_tickets"] * (df["tech_support"] == "No").astype(int)
    return df


def make_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        # Dense output keeps every comparison candidate compatible, including HGB.
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ])


def main():
    (ROOT / "reports/figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    raw = load_or_create_data(ROOT / "data/churn_customers.csv")
    X, y = engineer_features(raw.drop(columns="churn")), (raw["churn"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.22, stratify=y, random_state=42)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=350, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=.06, max_leaf_nodes=20, random_state=42),
    }
    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = Pipeline([("preprocessor", make_preprocessor(X)), ("model", model)])
        pipe.fit(X_train, y_train)
        proba, pred = pipe.predict_proba(X_test)[:, 1], pipe.predict(X_test)
        results[name] = {"roc_auc": round(roc_auc_score(y_test, proba), 3), "avg_precision": round(average_precision_score(y_test, proba), 3), "precision": round(precision_score(y_test, pred), 3), "recall": round(recall_score(y_test, pred), 3), "f1": round(f1_score(y_test, pred), 3)}
        fitted[name] = pipe
    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best = fitted[best_name]
    joblib.dump(best, ROOT / "models/churn_pipeline.joblib")
    metrics = {"best_model": best_name, "models": results, "test_classification_report": classification_report(y_test, best.predict(X_test), target_names=["Stayed", "Churned"], output_dict=True)}
    (ROOT / "reports/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.countplot(data=raw, x="churn", hue="contract", ax=axes[0], palette="Set2")
    axes[0].set_title("Churn distribution by contract")
    sns.boxplot(data=raw, x="churn", y="monthly_charges", ax=axes[1], palette="Set2", hue="churn", legend=False)
    axes[1].set_title("Monthly charges vs. churn")
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/eda_overview.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(y_test, best.predict_proba(X_test)[:, 1], ax=axes[0], name=best_name)
    axes[0].set_title("Test ROC curve")
    ConfusionMatrixDisplay.from_predictions(y_test, best.predict(X_test), display_labels=["Stayed", "Churned"], cmap="Blues", ax=axes[1])
    axes[1].set_title("Test confusion matrix")
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/evaluation.png", dpi=150); plt.close(fig)
    print(f"Saved {best_name} pipeline. Test ROC-AUC: {results[best_name]['roc_auc']}")


if __name__ == "__main__":
    main()
