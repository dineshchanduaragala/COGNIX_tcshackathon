import json
from pathlib import Path
import sqlite3
import tempfile

from frictioniq.config import CURRENCY_CODE, CURRENCY_SYMBOL, USD_TO_INR_RATE, format_inr
from frictioniq.data_generator import anonymize_customer_id, generate_synthetic_sessions
from frictioniq.database import (
    compute_department_intelligence,
    compute_recovery_impact_analytics,
    init_db,
    load_sessions_df,
    load_tickets_df,
    migrate_usd_records_to_inr,
    save_sessions_df,
    update_session_predictions,
    update_ticket_status,
    upsert_recovery_tickets,
)
from frictioniq.friction_detector import detect_multi_signal_friction, detect_post_purchase_friction
from frictioniq.ml_predictor import (
    FEATURE_COLUMNS,
    predict_sessions_risk,
    predict_single_session,
    train_random_forest_model,
)
from frictioniq.recovery_engine import (
    CAUSE_SPECIFIC_ACTIONS,
    build_post_purchase_tickets,
    build_tickets_for_at_risk_sessions,
    recommend_post_purchase_recovery,
    recommend_recovery_for_session,
)


def test_indian_currency_formatting_and_constants():
    assert CURRENCY_SYMBOL == "₹"
    assert CURRENCY_CODE == "INR"
    assert format_inr(100000) == "₹1,00,000.00"
    assert format_inr(1000000) == "₹10,00,000.00"
    assert format_inr(1234.5) == "₹1,234.50"
    assert format_inr(-250000, decimals=0) == "-₹2,50,000"


def test_synthetic_1000_sessions_indian_market_and_anonymization():
    anon = anonymize_customer_id("user@example.com")
    assert anon.startswith("CUST-ANON-")
    assert "user" not in anon

    df = generate_synthetic_sessions(num_sessions=1000, seed=42)
    assert len(df) == 1000
    assert (df["currency_code"] == "INR").all()
    assert df["cart_value"].min() >= 499.0
    assert df["cart_value"].max() <= 75000.0
    assert df["cart_value"].median() >= 2500.0

    expected_scenarios = {
        "successful_purchase",
        "payment_failure",
        "delivery_uncertainty",
        "unclear_product_info",
        "unexpected_charges",
        "poor_recommendations",
        "negative_feedback",
    }
    assert set(df["scenario_label"].unique()) == expected_scenarios
    assert df["customer_id"].str.startswith("CUST-ANON-").all()
    assert not df["events_json"].str.contains(r"\$", regex=True).any()

    pp_rows = df[df["post_purchase_issue_type"] != "None"]
    assert len(pp_rows) > 0
    assert (pp_rows["converted"] == 1).all()


def test_random_forest_features_leakage_free_and_revenue_exposure():
    df = generate_synthetic_sessions(num_sessions=1000, seed=42)
    forbidden = {
        "abandoned",
        "converted",
        "stage_reached",
        "order_delay_days",
        "refund_pending_days",
        "return_attempts",
        "damage_reported",
        "cancellation_requested",
        "post_purchase_issue_type",
    }
    assert forbidden.isdisjoint(set(FEATURE_COLUMNS))
    assert set(FEATURE_COLUMNS).issubset(set(df.columns))

    bundle = train_random_forest_model(df, random_state=42)
    metrics = bundle["metrics"]
    assert metrics["train_rows"] == 750
    assert metrics["test_rows"] == 250
    assert 0.72 <= metrics["roc_auc"] <= 0.99

    scored = predict_sessions_risk(df, bundle)
    assert "predicted_risk_prob" in scored.columns
    assert "revenue_exposure" in scored.columns
    sample = scored.iloc[0]
    assert abs(sample["revenue_exposure"] - round(sample["cart_value"] * sample["predicted_risk_prob"], 2)) <= 0.02


def test_post_purchase_friction_and_policy_safe_inr_recommendations():
    banned_phrases = ["guaranteed delivery", "guaranteed ", "waived", "discount code", "free shipping", "10% off", "refund approved", "$", "USD"]
    for key, spec in CAUSE_SPECIFIC_ACTIONS.items():
        combined = (spec["action"] + " " + spec["template"]).lower()
        for phrase in banned_phrases:
            assert phrase.lower() not in combined, f"Forbidden phrase '{phrase}' found in {key}"

    sample_orders = [
        {"converted": 1, "cart_value": 4500.0, "order_delay_days": 4, "refund_pending_days": 0, "return_attempts": 0, "damage_reported": 0, "cancellation_requested": 0},
        {"converted": 1, "cart_value": 6200.0, "order_delay_days": 0, "refund_pending_days": 7, "return_attempts": 0, "damage_reported": 0, "cancellation_requested": 0},
        {"converted": 1, "cart_value": 2499.0, "order_delay_days": 0, "refund_pending_days": 0, "return_attempts": 3, "damage_reported": 0, "cancellation_requested": 0},
        {"converted": 1, "cart_value": 12999.0, "order_delay_days": 0, "refund_pending_days": 0, "return_attempts": 0, "damage_reported": 1, "cancellation_requested": 0},
        {"converted": 1, "cart_value": 3499.0, "order_delay_days": 0, "refund_pending_days": 0, "return_attempts": 0, "damage_reported": 0, "cancellation_requested": 1},
    ]
    expected_types = ["Delayed Order", "Pending Refund", "Return Difficulty", "Damaged Product", "Cancellation Concern"]
    for order, exp_type in zip(sample_orders, expected_types):
        rec = recommend_post_purchase_recovery(order, use_gemini=False)
        assert rec["friction_analysis"]["primary_friction"] == exp_type
        assert rec["message_source"] == "Deterministic Template Fallback"
        assert "₹" in rec["customer_message"]
        assert "$" not in rec["customer_message"]


def test_one_time_usd_to_inr_migration_prevents_double_conversion():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "legacy_usd.db"
        init_db(db_path)

        # Insert legacy USD session and ticket explicitly marked USD
        df = generate_synthetic_sessions(num_sessions=5, seed=11)
        df["cart_value"] = 100.0
        df["shipping_fee"] = 10.0
        df["unexpected_fee_amount"] = 20.0
        df["revenue_exposure"] = 50.0
        df["events_json"] = '[{"detail": "Cart value $100.00"}]'
        df["currency_code"] = "USD"
        save_sessions_df(df, db_path)

        upsert_recovery_tickets(
            [
                {
                    "ticket_id": "TKT-LEGACY-1",
                    "session_id": df.iloc[0]["session_id"],
                    "customer_id": df.iloc[0]["customer_id"],
                    "priority": "High",
                    "assigned_department": "Payment Operations",
                    "primary_root_cause": "Payment issue",
                    "recommended_action": "Retry UPI",
                    "customer_message": "Your $100.00 cart failed.",
                    "message_source": "Deterministic Template Fallback",
                    "revenue_exposure": 50.0,
                    "status": "Open",
                    "currency_code": "USD",
                }
            ],
            replace=True,
            db_path=db_path,
        )

        res1 = migrate_usd_records_to_inr(rate=USD_TO_INR_RATE, db_path=db_path)
        assert res1["migrated_sessions"] == 5
        assert res1["migrated_tickets"] == 1

        # Second call must be a no-op (no duplicate conversion!)
        res2 = migrate_usd_records_to_inr(rate=USD_TO_INR_RATE, db_path=db_path)
        assert res2["migrated_sessions"] == 0
        assert res2["migrated_tickets"] == 0

        s_after = load_sessions_df(db_path).iloc[0]
        assert s_after["cart_value"] == round(100.0 * USD_TO_INR_RATE, 2)
        assert s_after["currency_code"] == "INR"
        assert "₹" in s_after["events_json"]

        t_after = load_tickets_df(db_path).iloc[0]
        assert t_after["revenue_exposure"] == round(50.0 * USD_TO_INR_RATE, 2)
        assert "₹" in t_after["customer_message"]
        assert "$" not in t_after["customer_message"]


def test_friction_dna_department_intelligence_and_deduplicated_impact_analytics():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_frictioniq.db"
        init_db(db_path)

        df = generate_synthetic_sessions(num_sessions=1000, seed=7)
        save_sessions_df(df, db_path)
        bundle = train_random_forest_model(df, random_state=7)
        scored = predict_sessions_risk(df, bundle)

        frictions_col, causes_col, depts_col, pp_col, pp_depts = [], [], [], [], []
        for _, row in scored.iterrows():
            r_dict = row.to_dict()
            det = detect_multi_signal_friction(r_dict)
            frictions_col.append(json.dumps(det["frictions"]))
            causes_col.append(det["primary_root_cause"])
            depts_col.append(det["assigned_department"])

            pp_det = detect_post_purchase_friction(r_dict)
            pp_col.append(json.dumps(pp_det["frictions"]))
            pp_depts.append(pp_det["assigned_department"])

        scored["detected_frictions_json"] = frictions_col
        scored["primary_root_cause"] = causes_col
        scored["assigned_department"] = depts_col
        scored["post_purchase_frictions_json"] = pp_col
        scored["post_purchase_department"] = pp_depts
        update_session_predictions(scored, db_path)

        multi_sess = {
            "payment_failure_count": 2,
            "payment_retry_count": 2,
            "page_load_ms": 1800,
            "delivery_checks": 4,
            "estimated_delivery_days": 8,
            "cart_value": 8500.0,
        }
        dna = detect_multi_signal_friction(multi_sess)
        assert dna["primary_friction"] == "Payment Failure"
        assert dna["secondary_friction"] == "Delivery Uncertainty"
        assert len(dna["frictions"]) >= 2

        tickets = build_tickets_for_at_risk_sessions(scored, max_tickets=40)
        pp_tickets = build_post_purchase_tickets(scored, max_tickets=15)
        upsert_recovery_tickets(tickets + pp_tickets, replace=True, db_path=db_path)

        dup_ticket = dict(tickets[0])
        dup_ticket["ticket_id"] = "TKT-DUP-TEST-01"
        dup_ticket["status"] = "Recovered (Simulated)"
        upsert_recovery_tickets([dup_ticket], replace=False, db_path=db_path)

        impact = compute_recovery_impact_analytics(db_path)
        assert impact["total_tickets"] == len(tickets) + len(pp_tickets) + 1
        assert impact["unique_ticketed_sessions"] <= len(tickets) + len(pp_tickets)
        assert impact["simulated_recovered_revenue"] == round(float(tickets[0]["revenue_exposure"]), 2)

        loaded_sessions = load_sessions_df(db_path)
        assert len(loaded_sessions) == 1000
        loaded_tickets = load_tickets_df(db_path)
        assert len(loaded_tickets) == impact["total_tickets"]
        assert update_ticket_status(tickets[1]["ticket_id"], "Action Sent (Simulated)", "Sent UPI retry link", db_path)

        dept_df = compute_department_intelligence(db_path)
        assert len(dept_df) == 5
        assert dept_df["Total Tickets"].sum() == impact["total_tickets"]


def test_invalid_gemini_key_graceful_fallback():
    session = {
        "cart_value": 5499.0,
        "payment_failure_count": 1,
        "payment_retry_count": 1,
        "page_load_ms": 1300.0,
        "predicted_risk_prob": 0.72,
    }
    rec = recommend_recovery_for_session(session, use_gemini=True, api_key="invalid-dummy-key")
    assert rec["message_source"] == "Deterministic Template Fallback"
    assert "₹5,499.00" in rec["customer_message"]


def test_recovery_what_if_simulator_reduces_risk_and_exposure():
    df = generate_synthetic_sessions(num_sessions=300, seed=9)
    bundle = train_random_forest_model(df, random_state=9)

    before = {
        "cart_value": 12500.0,
        "payment_failure_count": 2,
        "payment_retry_count": 2,
        "delivery_checks": 4,
        "estimated_delivery_days": 8,
        "shipping_fee": 299.0,
        "unexpected_fee_amount": 899.0,
        "product_clarity_score": 0.40,
        "spec_faq_clicks": 5,
        "comparison_count": 4,
        "recommendation_relevance_score": 0.30,
        "recommendation_clicks": 3,
        "coupon_attempts": 3,
        "coupon_failed_count": 2,
        "page_load_ms": 2200.0,
        "checkout_duration_sec": 180.0,
        "is_mobile": 1,
        "is_new_customer": 0,
        "feedback_sentiment_score": -0.60,
        "feedback_text": "Card failed twice and unexpected charges appeared.",
        "stage_reached": "Payment",
    }
    before_pred = predict_single_session(before, bundle)

    after = dict(before)
    after.update(
        {
            "payment_failure_count": 0,
            "payment_retry_count": 0,
            "delivery_checks": 1,
            "estimated_delivery_days": 3,
            "shipping_fee": 0.0,
            "unexpected_fee_amount": 0.0,
            "product_clarity_score": 0.90,
            "spec_faq_clicks": 1,
            "comparison_count": 1,
            "recommendation_relevance_score": 0.88,
            "recommendation_clicks": 1,
            "coupon_failed_count": 0,
            "page_load_ms": 420.0,
            "checkout_duration_sec": 60.0,
            "feedback_sentiment_score": 0.45,
        }
    )
    after_pred = predict_single_session(after, bundle)
    assert after_pred["predicted_risk_prob"] < before_pred["predicted_risk_prob"]
    assert after_pred["revenue_exposure"] < before_pred["revenue_exposure"]
