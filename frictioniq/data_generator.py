from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Dict, List
import numpy as np
import pandas as pd

from frictioniq.config import CURRENCY_CODE, format_inr


SCENARIOS: Dict[str, float] = {
    "successful_purchase": 0.42,
    "payment_failure": 0.13,
    "delivery_uncertainty": 0.11,
    "unclear_product_info": 0.10,
    "unexpected_charges": 0.10,
    "poor_recommendations": 0.08,
    "negative_feedback": 0.06,
}

FEEDBACK_BANK: Dict[str, List[str]] = {
    "successful_purchase": [
        "Smooth checkout and clear delivery timeline.",
        "Specs were accurate and payment went through on first try.",
        "Great product suggestions and transparent final pricing.",
        "",
    ],
    "payment_failure": [
        "Card declined twice with gateway timeout error during 3DS check.",
        "UPI payment kept spinning and failed at final confirmation.",
        "Payment failed even though bank app approved the transaction.",
    ],
    "delivery_uncertainty": [
        "No guaranteed arrival date shown, just a vague 5-12 day range.",
        "Delivery window kept changing between product page and checkout.",
        "Unclear shipping SLA before paying; cannot risk late arrival.",
    ],
    "unclear_product_info": [
        "Sizing chart and compatibility specs are missing from description.",
        "Product dimensions and connector details are confusing.",
        "Unclear whether warranty and accessories are included.",
    ],
    "unexpected_charges": [
        "Final total jumped at checkout due to surprise handling & shipping fee.",
        "Promo code advertised on homepage failed at checkout.",
        "Unexpected surcharge added only on the last payment step.",
    ],
    "poor_recommendations": [
        "Recommended accessories are completely incompatible with this model.",
        "Suggested alternatives didn't match my search or price range.",
        "Irrelevant product recommendations cluttered the product page.",
    ],
    "negative_feedback": [
        "Very frustrating browsing experience; support chat gave canned replies.",
        "Poor checkout experience and confusing policies. Disappointed.",
        "Had bad past return experience and lost confidence before ordering.",
    ],
}


def anonymize_customer_id(raw_id: str) -> str:
    digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:10].upper()
    return f"CUST-ANON-{digest}"


def generate_synthetic_sessions(num_sessions: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate 1,000 realistic synthetic e-commerce customer sessions covering
    successful purchases and 6 key friction scenarios with natural overlap
    and zero target leakage.
    """
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc)

    scenario_names = list(SCENARIOS.keys())
    scenario_probs = list(SCENARIOS.values())
    devices = ["mobile", "desktop", "tablet"]
    segments = ["New", "Returning", "VIP", "Price-Sensitive"]

    # Pool of 360 anonymized returning/new customers
    customer_pool = [anonymize_customer_id(f"raw-user-{i}@shop.example") for i in range(1, 361)]

    rows: List[dict] = []
    for idx in range(1, num_sessions + 1):
        sid = f"SESS-{idx:05d}"
        cid = customer_pool[int(rng.integers(0, len(customer_pool)))]
        scenario = str(rng.choice(scenario_names, p=scenario_probs))
        device = str(rng.choice(devices, p=[0.58, 0.34, 0.08]))
        segment = str(rng.choice(segments, p=[0.28, 0.34, 0.16, 0.22]))
        started_at = now - timedelta(hours=int(rng.integers(1, 24 * 30)), minutes=int(rng.integers(0, 60)))

        # Realistic Indian e-commerce cart values (₹499 to ₹75,000, median ~₹5,500)
        cart_value = round(float(np.clip(rng.lognormal(mean=8.6, sigma=0.65), 499.0, 75000.0)), 2)

        # Baseline pre-abandonment behavioral signals
        payment_failure_count = 0
        payment_retry_count = 0
        delivery_checks = int(rng.integers(0, 2))
        estimated_delivery_days = int(rng.integers(2, 5))
        shipping_fee = float(rng.choice([0.0, 49.0, 99.0], p=[0.55, 0.25, 0.20]))
        unexpected_fee_amount = 0.0
        product_clarity_score = round(float(rng.uniform(0.75, 0.96)), 2)
        spec_faq_clicks = int(rng.integers(0, 2))
        comparison_count = int(rng.integers(0, 3))
        recommendation_relevance = round(float(rng.uniform(0.65, 0.95)), 2)
        recommendation_clicks = int(rng.integers(0, 3))
        coupon_attempts = int(rng.integers(0, 2))
        coupon_failed_count = 0
        page_load_ms = round(float(np.clip(rng.normal(460, 140), 180, 1600)), 1)
        checkout_dur = round(float(rng.uniform(35, 115)), 1)
        feedback_sentiment = round(float(rng.uniform(0.15, 0.75)), 2)

        # Scenario signals + realistic stochastic abandonment outcomes
        if scenario == "successful_purchase":
            abandoned = int(rng.random() < 0.12)
            # Some healthy sessions still encounter mild friction they overcome
            if rng.random() < 0.18:
                delivery_checks = 2
            if rng.random() < 0.15:
                comparison_count = 3
            if rng.random() < 0.12:
                coupon_attempts = 2
                coupon_failed_count = 1
        elif scenario == "payment_failure":
            payment_failure_count = int(rng.integers(1, 4))
            payment_retry_count = int(rng.integers(1, 4))
            page_load_ms = round(float(rng.uniform(950, 3200)), 1)
            checkout_dur = round(float(rng.uniform(90, 250)), 1)
            feedback_sentiment = round(float(rng.uniform(-0.75, -0.10)), 2)
            abandoned = int(rng.random() < 0.78)
        elif scenario == "delivery_uncertainty":
            delivery_checks = int(rng.integers(3, 7))
            estimated_delivery_days = int(rng.integers(6, 13))
            shipping_fee = round(float(rng.uniform(149.0, 499.0)), 2)
            feedback_sentiment = round(float(rng.uniform(-0.60, 0.05)), 2)
            abandoned = int(rng.random() < 0.72)
        elif scenario == "unclear_product_info":
            product_clarity_score = round(float(rng.uniform(0.25, 0.58)), 2)
            spec_faq_clicks = int(rng.integers(3, 8))
            comparison_count = int(rng.integers(3, 8))
            feedback_sentiment = round(float(rng.uniform(-0.55, 0.05)), 2)
            abandoned = int(rng.random() < 0.70)
        elif scenario == "unexpected_charges":
            unexpected_fee_amount = round(float(rng.uniform(199.0, 1499.0)), 2)
            shipping_fee = round(float(rng.uniform(149.0, 599.0)), 2)
            coupon_attempts = int(rng.integers(2, 5))
            coupon_failed_count = int(rng.integers(1, coupon_attempts + 1))
            feedback_sentiment = round(float(rng.uniform(-0.70, -0.05)), 2)
            abandoned = int(rng.random() < 0.76)
        elif scenario == "poor_recommendations":
            recommendation_relevance = round(float(rng.uniform(0.10, 0.42)), 2)
            recommendation_clicks = int(rng.integers(2, 6))
            comparison_count = int(rng.integers(2, 5))
            feedback_sentiment = round(float(rng.uniform(-0.45, 0.10)), 2)
            abandoned = int(rng.random() < 0.66)
        else:  # negative_feedback
            feedback_sentiment = round(float(rng.uniform(-0.90, -0.35)), 2)
            page_load_ms = round(float(rng.uniform(700, 2100)), 1)
            abandoned = int(rng.random() < 0.74)

        converted = 1 - abandoned

        # Stage reached consistent with scenario & outcome
        if converted:
            stage_reached = "Completed"
        elif scenario == "payment_failure":
            stage_reached = "Payment"
        elif scenario in ("delivery_uncertainty", "unexpected_charges"):
            stage_reached = "Checkout"
        elif scenario == "unclear_product_info":
            stage_reached = str(rng.choice(["Product View", "Cart"], p=[0.6, 0.4]))
        elif scenario == "poor_recommendations":
            stage_reached = str(rng.choice(["Discovery", "Product View", "Cart"], p=[0.3, 0.5, 0.2]))
        else:
            stage_reached = str(rng.choice(["Cart", "Checkout"], p=[0.55, 0.45]))

        # Post-purchase signals (strictly separated from pre-abandonment ML features; only on completed orders)
        post_issue = "None"
        order_delay_days = 0
        refund_pending_days = 0
        return_attempts = 0
        damage_reported = 0
        cancellation_requested = 0
        if converted and rng.random() < 0.24:
            post_issue = str(
                rng.choice(
                    [
                        "Delayed Order",
                        "Pending Refund",
                        "Return Difficulty",
                        "Damaged Product",
                        "Cancellation Concern",
                    ],
                    p=[0.30, 0.20, 0.20, 0.15, 0.15],
                )
            )
            if post_issue == "Delayed Order":
                order_delay_days = int(rng.integers(2, 8))
            elif post_issue == "Pending Refund":
                refund_pending_days = int(rng.integers(4, 15))
            elif post_issue == "Return Difficulty":
                return_attempts = int(rng.integers(2, 5))
            elif post_issue == "Damaged Product":
                damage_reported = 1
            elif post_issue == "Cancellation Concern":
                cancellation_requested = 1

        # Feedback text
        fb_choices = FEEDBACK_BANK[scenario]
        fb_text = str(rng.choice(fb_choices)) if (scenario != "successful_purchase" or rng.random() < 0.35) else ""
        if post_issue == "Delayed Order":
            fb_text = f"Order shipment delayed by {order_delay_days} days with unclear carrier update."
        elif post_issue == "Pending Refund":
            fb_text = f"Refund has been pending for {refund_pending_days} days without settlement confirmation."
        elif post_issue == "Return Difficulty":
            fb_text = f"Tried submitting return request {return_attempts} times; portal error prevented label generation."
        elif post_issue == "Damaged Product":
            fb_text = "Package arrived damaged and outer seal was torn during transit."
        elif post_issue == "Cancellation Concern":
            fb_text = "Requested order cancellation shortly after purchase before dispatch."

        # Build realistic chronological journey events
        t_cur = started_at
        events = [
            {"ts": t_cur.isoformat(), "stage": "Discovery", "event": "landing_page_view", "detail": f"Entered via {device}"},
        ]
        t_cur += timedelta(seconds=int(rng.integers(15, 60)))
        events.append({"ts": t_cur.isoformat(), "stage": "Product View", "event": "product_detail_view", "detail": f"Clarity score {product_clarity_score}"})

        if spec_faq_clicks >= 2:
            t_cur += timedelta(seconds=25)
            events.append({"ts": t_cur.isoformat(), "stage": "Product View", "event": "spec_and_faq_lookup", "detail": f"{spec_faq_clicks} spec/FAQ clicks, {comparison_count} comparisons"})
        if recommendation_clicks > 0:
            t_cur += timedelta(seconds=20)
            events.append({"ts": t_cur.isoformat(), "stage": "Product View", "event": "recommendation_click", "detail": f"Clicked {recommendation_clicks} suggested items (relevance={recommendation_relevance})"})
        if stage_reached in ("Cart", "Checkout", "Payment", "Completed"):
            t_cur += timedelta(seconds=30)
            events.append({"ts": t_cur.isoformat(), "stage": "Cart", "event": "add_to_cart", "detail": f"Cart value {format_inr(cart_value)}"})
        if delivery_checks >= 2:
            t_cur += timedelta(seconds=22)
            events.append({"ts": t_cur.isoformat(), "stage": "Checkout", "event": "delivery_estimator_check", "detail": f"{delivery_checks} ETA checks (est. {estimated_delivery_days} days)"})
        if coupon_attempts > 0 or unexpected_fee_amount > 0:
            t_cur += timedelta(seconds=24)
            events.append({"ts": t_cur.isoformat(), "stage": "Checkout", "event": "pricing_and_fee_review", "detail": f"Shipping {format_inr(shipping_fee)}, extra fee {format_inr(unexpected_fee_amount)}, failed coupons={coupon_failed_count}"})
        if stage_reached in ("Checkout", "Payment", "Completed"):
            t_cur += timedelta(seconds=35)
            events.append({"ts": t_cur.isoformat(), "stage": "Checkout", "event": "checkout_initiated", "detail": f"Checkout duration {checkout_dur:.0f}s, avg load {page_load_ms:.0f}ms"})
        if stage_reached in ("Payment", "Completed") or payment_failure_count > 0:
            t_cur += timedelta(seconds=30)
            status_lbl = "payment_failed" if (payment_failure_count > 0 and abandoned) else ("payment_succeeded" if converted else "payment_cancelled")
            events.append({"ts": t_cur.isoformat(), "stage": "Payment", "event": status_lbl, "detail": f"Failures={payment_failure_count}, retries={payment_retry_count}"})
        if converted:
            t_cur += timedelta(seconds=15)
            events.append({"ts": t_cur.isoformat(), "stage": "Completed", "event": "order_confirmed", "detail": f"Order confirmed for {format_inr(cart_value)}"})
        else:
            t_cur += timedelta(seconds=15)
            events.append({"ts": t_cur.isoformat(), "stage": stage_reached, "event": "session_abandoned", "detail": f"Exited at {stage_reached}"})

        session_dur = round(float((t_cur - started_at).total_seconds() + checkout_dur), 1)

        rows.append(
            {
                "session_id": sid,
                "customer_id": cid,
                "started_at": started_at.isoformat(),
                "device_type": device,
                "customer_segment": segment,
                "scenario_label": scenario,
                "stage_reached": stage_reached,
                "cart_value": cart_value,
                "abandoned": abandoned,
                "converted": converted,
                "payment_failure_count": payment_failure_count,
                "payment_retry_count": payment_retry_count,
                "delivery_checks": delivery_checks,
                "estimated_delivery_days": estimated_delivery_days,
                "shipping_fee": shipping_fee,
                "unexpected_fee_amount": unexpected_fee_amount,
                "product_clarity_score": product_clarity_score,
                "spec_faq_clicks": spec_faq_clicks,
                "comparison_count": comparison_count,
                "recommendation_relevance_score": recommendation_relevance,
                "recommendation_clicks": recommendation_clicks,
                "coupon_attempts": coupon_attempts,
                "coupon_failed_count": coupon_failed_count,
                "page_load_ms": page_load_ms,
                "checkout_duration_sec": checkout_dur,
                "session_duration_sec": session_dur,
                "is_mobile": int(device == "mobile"),
                "is_new_customer": int(segment == "New"),
                "feedback_text": fb_text,
                "feedback_sentiment_score": feedback_sentiment,
                "events_json": json.dumps(events),
                "is_synthetic": 1,
                "post_purchase_issue_type": post_issue,
                "order_delay_days": order_delay_days,
                "refund_pending_days": refund_pending_days,
                "return_attempts": return_attempts,
                "damage_reported": damage_reported,
                "cancellation_requested": cancellation_requested,
                "post_purchase_frictions_json": "[]",
                "post_purchase_department": "",
                "currency_code": CURRENCY_CODE,
            }
        )

    return pd.DataFrame(rows)
