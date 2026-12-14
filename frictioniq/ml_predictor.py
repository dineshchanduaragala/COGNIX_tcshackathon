from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from frictioniq.config import MODEL_PATH

# Strictly pre-abandonment behavioral, product, payment-attempt, and feedback features (NO target leakage)
FEATURE_COLUMNS: List[str] = [
    "cart_value",
    "payment_failure_count",
    "payment_retry_count",
    "delivery_checks",
    "estimated_delivery_days",
    "shipping_fee",
    "unexpected_fee_amount",
    "product_clarity_score",
    "spec_faq_clicks",
    "comparison_count",
    "recommendation_relevance_score",
    "recommendation_clicks",
    "coupon_attempts",
    "coupon_failed_count",
    "page_load_ms",
    "checkout_duration_sec",
    "is_mobile",
    "is_new_customer",
    "feedback_sentiment_score",
]


def classify_risk_tier(prob: float) -> str:
    if prob >= 0.65:
        return "High"
    if prob >= 0.35:
        return "Medium"
    return "Low"


def train_random_forest_model(df: pd.DataFrame, random_state: int = 42) -> Dict[str, Any]:
    """
    Train a RandomForestClassifier on strictly leakage-safe features using a
    stratified 75/25 train/test split and return evaluation metrics + artifact.
    """
    X = df[FEATURE_COLUMNS].fillna(0.0).astype(float)
    y = df["abandoned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    importances = [
        {"feature": col, "importance": round(float(imp), 4)}
        for col, imp in sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda x: x[1], reverse=True)
    ]

    bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
        "feature_importances": importances,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def predict_sessions_risk(df: pd.DataFrame, model_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Predict abandonment probability, risk tier, and revenue exposure (cart_value * prob)."""
    out = df.copy()
    model: RandomForestClassifier = model_bundle["model"]
    cols: List[str] = model_bundle["feature_columns"]
    X = out[cols].fillna(0.0).astype(float)
    probs = model.predict_proba(X)[:, 1]

    out["predicted_risk_prob"] = np.round(probs, 4)
    out["risk_tier"] = [classify_risk_tier(float(p)) for p in probs]
    out["revenue_exposure"] = np.round(out["cart_value"].astype(float) * out["predicted_risk_prob"], 2)
    return out


def predict_single_session(session_dict: Dict[str, Any], model_bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Predict abandonment risk and revenue exposure for a single simulated or live session."""
    model: RandomForestClassifier = model_bundle["model"]
    cols: List[str] = model_bundle["feature_columns"]
    row_df = pd.DataFrame([{c: float(session_dict.get(c, 0.0)) for c in cols}])
    prob = round(float(model.predict_proba(row_df)[:, 1][0]), 4)
    cart_val = float(session_dict.get("cart_value", 0.0))
    return {
        "predicted_risk_prob": prob,
        "risk_tier": classify_risk_tier(prob),
        "revenue_exposure": round(cart_val * prob, 2),
    }
