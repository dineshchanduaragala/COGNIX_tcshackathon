from typing import Any, Dict, List

from frictioniq.config import format_inr


FRICTION_TO_DEPARTMENT: Dict[str, str] = {
    "Payment Failure": "Payment Operations",
    "Delivery Uncertainty": "Logistics",
    "Unclear Product Information": "Product",
    "Unexpected Charges": "Marketing",
    "Poor Recommendations": "Marketing",
    "Negative Feedback": "Customer Support",
    "General Checkout Hesitation": "Marketing",
}

FRICTION_TO_ROOT_CAUSE: Dict[str, str] = {
    "Payment Failure": "Payment gateway timeout / 3DS authentication failure causing checkout drop-off",
    "Delivery Uncertainty": "Unclear arrival SLA and repeated shipping estimator checks before purchase",
    "Unclear Product Information": "Missing technical specs / sizing clarity forcing excessive FAQ & comparison loops",
    "Unexpected Charges": "Late checkout surcharge & failed promo validation causing price shock",
    "Poor Recommendations": "Low-relevance cross-sell suggestions misaligned with shopper intent",
    "Negative Feedback": "Negative customer sentiment / unresolved service concern eroding purchase trust",
    "General Checkout Hesitation": "Unresolved purchase hesitation during cart/checkout evaluation",
}


def detect_multi_signal_friction(session: Dict[str, Any]) -> Dict[str, Any]:
    """
    Rule-based multi-signal friction detector evaluating payment, delivery,
    product clarity, unexpected charges, recommendations, and feedback signals.
    """
    frictions: List[Dict[str, Any]] = []

    pay_fails = int(session.get("payment_failure_count", 0))
    pay_retries = int(session.get("payment_retry_count", 0))
    page_load = float(session.get("page_load_ms", 450.0))

    # 1. Payment Failure (multi-signal: failures OR retries + latency)
    if pay_fails >= 1 or (pay_retries >= 2 and page_load >= 1200):
        score = min(0.98, 0.65 + 0.12 * pay_fails + 0.05 * pay_retries)
        frictions.append(
            {
                "friction_type": "Payment Failure",
                "severity": "Critical" if pay_fails >= 2 else "High",
                "score": round(score, 3),
                "stage": "Payment",
                "evidence": [
                    f"{pay_fails} payment failure(s) and {pay_retries} retry attempt(s)",
                    f"Gateway/checkout latency at {page_load:.0f} ms",
                ],
            }
        )

    # 2. Delivery Uncertainty (multi-signal: estimator checks + lead time or fee)
    deliv_checks = int(session.get("delivery_checks", 0))
    est_days = int(session.get("estimated_delivery_days", 3))
    if deliv_checks >= 3 or (deliv_checks >= 2 and est_days >= 6):
        score = min(0.92, 0.52 + 0.08 * deliv_checks + 0.02 * est_days)
        frictions.append(
            {
                "friction_type": "Delivery Uncertainty",
                "severity": "High" if est_days >= 7 or deliv_checks >= 4 else "Medium",
                "score": round(score, 3),
                "stage": "Checkout",
                "evidence": [
                    f"Customer checked delivery estimator {deliv_checks} times",
                    f"Estimated delivery lead time is {est_days} days",
                ],
            }
        )

    # 3. Unclear Product Information (multi-signal: low clarity + FAQ/comparison behavior)
    clarity = float(session.get("product_clarity_score", 0.85))
    spec_clicks = int(session.get("spec_faq_clicks", 0))
    comp_count = int(session.get("comparison_count", 0))
    if clarity < 0.62 or (spec_clicks >= 3 and comp_count >= 3):
        score = min(0.90, 0.50 + (0.70 - min(0.70, clarity)) * 0.6 + 0.04 * spec_clicks)
        frictions.append(
            {
                "friction_type": "Unclear Product Information",
                "severity": "High" if clarity < 0.45 else "Medium",
                "score": round(score, 3),
                "stage": "Product View",
                "evidence": [
                    f"Product description clarity score is low ({clarity:.2f})",
                    f"{spec_clicks} spec/FAQ clicks and {comp_count} product comparisons",
                ],
            }
        )

    # 4. Unexpected Charges (multi-signal: surprise fees, high shipping, or failed promo codes in INR)
    unexpected_fee = float(session.get("unexpected_fee_amount", 0.0))
    ship_fee = float(session.get("shipping_fee", 0.0))
    coupon_failed = int(session.get("coupon_failed_count", 0))
    if unexpected_fee >= 150.0 or (coupon_failed >= 1 and ship_fee >= 99.0) or coupon_failed >= 2:
        score = min(0.94, 0.55 + (unexpected_fee / 3000.0) + 0.10 * coupon_failed)
        frictions.append(
            {
                "friction_type": "Unexpected Charges",
                "severity": "Critical" if unexpected_fee >= 600.0 else "High",
                "score": round(score, 3),
                "stage": "Checkout",
                "evidence": [
                    f"Unexpected surcharge {format_inr(unexpected_fee)} + shipping {format_inr(ship_fee)}",
                    f"{coupon_failed} promo code validation failure(s)",
                ],
            }
        )

    # 5. Poor Recommendations (multi-signal: low relevance + wasted clicks)
    rec_rel = float(session.get("recommendation_relevance_score", 0.75))
    rec_clicks = int(session.get("recommendation_clicks", 0))
    if rec_rel < 0.45 or (rec_clicks >= 3 and rec_rel < 0.55):
        score = min(0.85, 0.48 + (0.60 - rec_rel) * 0.7)
        frictions.append(
            {
                "friction_type": "Poor Recommendations",
                "severity": "Medium",
                "score": round(score, 3),
                "stage": "Product View",
                "evidence": [
                    f"Recommendation relevance score is {rec_rel:.2f}",
                    f"{rec_clicks} non-converting recommendation clicks",
                ],
            }
        )

    # 6. Negative Feedback (multi-signal: negative sentiment score + text presence)
    sent = float(session.get("feedback_sentiment_score", 0.0))
    fb_text = str(session.get("feedback_text", "") or "").strip()
    if sent <= -0.30 or (sent <= -0.15 and len(fb_text) > 10):
        score = min(0.93, 0.55 + abs(sent) * 0.35)
        frictions.append(
            {
                "friction_type": "Negative Feedback",
                "severity": "High" if sent <= -0.50 else "Medium",
                "score": round(score, 3),
                "stage": str(session.get("stage_reached", "Checkout")),
                "evidence": [
                    f"Negative customer sentiment score ({sent:.2f})",
                    f"Feedback: \"{fb_text[:120]}\"" if fb_text else "Low satisfaction signal detected",
                ],
            }
        )

    frictions.sort(key=lambda x: x["score"], reverse=True)

    if frictions:
        primary_type = frictions[0]["friction_type"]
        primary_severity = frictions[0]["severity"]
    else:
        primary_type = "No Major Friction"
        primary_severity = "Low"

    if primary_type == "No Major Friction" and float(session.get("predicted_risk_prob", 0.0)) >= 0.45:
        primary_type = "General Checkout Hesitation"
        primary_severity = "Medium"

    root_cause = FRICTION_TO_ROOT_CAUSE.get(primary_type, "Healthy purchase journey with minimal friction")
    department = FRICTION_TO_DEPARTMENT.get(primary_type, "Marketing")

    all_evidence: List[str] = []
    for f in frictions:
        all_evidence.extend(f["evidence"])

    return {
        "frictions": frictions,
        "primary_friction": primary_type,
        "secondary_friction": frictions[1]["friction_type"] if len(frictions) > 1 else "None",
        "primary_severity": primary_severity,
        "primary_root_cause": root_cause,
        "assigned_department": department,
        "supporting_evidence": all_evidence,
    }


POST_PURCHASE_TO_DEPARTMENT: Dict[str, str] = {
    "Delayed Order": "Logistics",
    "Pending Refund": "Payment Operations",
    "Return Difficulty": "Customer Support",
    "Damaged Product": "Logistics",
    "Cancellation Concern": "Customer Support",
}

POST_PURCHASE_TO_ROOT_CAUSE: Dict[str, str] = {
    "Delayed Order": "Carrier transit delay exceeding initial estimated arrival window",
    "Pending Refund": "Delayed payment gateway / bank refund settlement turnaround",
    "Return Difficulty": "Self-service return portal friction or RMA label generation failure",
    "Damaged Product": "Packaging or transit handling damage reported after delivery",
    "Cancellation Concern": "Post-order cancellation request before warehouse dispatch cutoff",
}


def detect_post_purchase_friction(session: Dict[str, Any]) -> Dict[str, Any]:
    """
    Separate post-purchase friction detector for completed orders (converted == 1).
    Does NOT feed into pre-abandonment ML risk prediction.
    """
    frictions: List[Dict[str, Any]] = []
    if int(session.get("converted", 0)) != 1:
        return {
            "frictions": [],
            "primary_friction": "Not Applicable (Order Not Placed)",
            "secondary_friction": "None",
            "primary_severity": "Low",
            "primary_root_cause": "Session did not convert; post-purchase checks apply to placed orders only.",
            "assigned_department": "",
            "supporting_evidence": [],
        }

    delay_days = int(session.get("order_delay_days", 0))
    refund_days = int(session.get("refund_pending_days", 0))
    ret_attempts = int(session.get("return_attempts", 0))
    damaged = int(session.get("damage_reported", 0))
    cancel_req = int(session.get("cancellation_requested", 0))

    if delay_days >= 2:
        frictions.append(
            {
                "friction_type": "Delayed Order",
                "severity": "Critical" if delay_days >= 5 else "High",
                "score": round(min(0.95, 0.58 + 0.06 * delay_days), 3),
                "stage": "Post-Purchase Fulfillment",
                "evidence": [f"Shipment delayed by {delay_days} day(s) beyond initial estimate"],
            }
        )
    if refund_days >= 3:
        frictions.append(
            {
                "friction_type": "Pending Refund",
                "severity": "Critical" if refund_days >= 10 else "High",
                "score": round(min(0.96, 0.56 + 0.03 * refund_days), 3),
                "stage": "Post-Purchase Settlement",
                "evidence": [f"Refund settlement pending for {refund_days} day(s)"],
            }
        )
    if ret_attempts >= 2:
        frictions.append(
            {
                "friction_type": "Return Difficulty",
                "severity": "High" if ret_attempts >= 3 else "Medium",
                "score": round(min(0.92, 0.52 + 0.10 * ret_attempts), 3),
                "stage": "Post-Purchase Returns",
                "evidence": [f"{ret_attempts} failed self-service return portal attempt(s)"],
            }
        )
    if damaged >= 1:
        frictions.append(
            {
                "friction_type": "Damaged Product",
                "severity": "Critical",
                "score": 0.94,
                "stage": "Post-Purchase Delivery",
                "evidence": ["Customer reported physical or transit damage upon delivery"],
            }
        )
    if cancel_req >= 1:
        frictions.append(
            {
                "friction_type": "Cancellation Concern",
                "severity": "High",
                "score": 0.82,
                "stage": "Post-Purchase Fulfillment",
                "evidence": ["Customer requested post-purchase cancellation review"],
            }
        )

    frictions.sort(key=lambda x: x["score"], reverse=True)
    if frictions:
        primary_type = frictions[0]["friction_type"]
        primary_sev = frictions[0]["severity"]
        secondary_type = frictions[1]["friction_type"] if len(frictions) > 1 else "None"
        root_cause = POST_PURCHASE_TO_ROOT_CAUSE.get(primary_type, "")
        dept = POST_PURCHASE_TO_DEPARTMENT.get(primary_type, "Customer Support")
    else:
        primary_type = "Healthy Post-Purchase"
        primary_sev = "Low"
        secondary_type = "None"
        root_cause = "No post-purchase friction detected"
        dept = ""

    evidence: List[str] = []
    for f in frictions:
        evidence.extend(f["evidence"])

    return {
        "frictions": frictions,
        "primary_friction": primary_type,
        "secondary_friction": secondary_type,
        "primary_severity": primary_sev,
        "primary_root_cause": root_cause,
        "assigned_department": dept,
        "supporting_evidence": evidence,
    }
