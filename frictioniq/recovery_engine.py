from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional, Tuple
import uuid
import pandas as pd

from frictioniq.config import CURRENCY_CODE, GEMINI_API_KEY, GEMINI_MODEL, format_inr
from frictioniq.friction_detector import detect_multi_signal_friction, detect_post_purchase_friction

logger = logging.getLogger("frictioniq.recovery")


CAUSE_SPECIFIC_ACTIONS: Dict[str, Dict[str, str]] = {
    "Payment Failure": {
        "department": "Payment Operations",
        "action": "Send 1-click alternative payment retry link (UPI / Wallet / NetBanking / Cards) and route away from failing gateway.",
        "template": (
            "We noticed your payment for your {cart_value_fmt} cart encountered a temporary gateway error. "
            "Complete checkout smoothly in one click using UPI, Wallet, NetBanking, or another supported method without re-entering card details."
        ),
    },
    "Delivery Uncertainty": {
        "department": "Logistics",
        "action": "Provide transparent estimated carrier transit window, real-time tracking preview, and fulfillment hub status.",
        "template": (
            "Thanks for checking shipping options for your {cart_value_fmt} order! "
            "Based on current carrier estimates from our nearest fulfillment hub, estimated transit is approximately {est_days} business days, with live tracking provided once dispatched."
        ),
    },
    "Unclear Product Information": {
        "department": "Product",
        "action": "Deliver interactive sizing/compatibility spec sheet and connect shopper with a product specialist.",
        "template": (
            "Still comparing specifications for your {cart_value_fmt} selection? "
            "Here is a verified compatibility & dimensions guide tailored to your item, plus instant access to a product specialist if you need sizing confirmation."
        ),
    },
    "Unexpected Charges": {
        "department": "Marketing",
        "action": "Display itemized pre-checkout GST, shipping, and fee breakdown and verify valid promo eligibility before payment.",
        "template": (
            "We want checkout pricing to be 100% transparent on your {cart_value_fmt} cart. "
            "Please review the itemized shipping, tax, and fee breakdown ({unexpected_fee_fmt}) in your cart summary and verify any eligible promo code terms prior to checkout."
        ),
    },
    "Poor Recommendations": {
        "department": "Marketing",
        "action": "Replace incompatible add-ons with verified compatible alternatives matched to browsing intent.",
        "template": (
            "We noticed our earlier suggestions missed the mark while you browsed your {cart_value_fmt} selection. "
            "We curated verified compatible alternatives with top customer ratings so you can compare the exact fit."
        ),
    },
    "Negative Feedback": {
        "department": "Customer Support",
        "action": "Trigger priority human support callback, acknowledge feedback, and review open service/policy concern.",
        "template": (
            "Thank you for sharing your candid feedback. We have routed your {cart_value_fmt} session to a Customer Support specialist "
            "to review your concern directly and assist you."
        ),
    },
    "General Checkout Hesitation": {
        "department": "Marketing",
        "action": "Send friction-free cart reminder with FAQ & checkout support link (no blanket discount).",
        "template": (
            "Your {cart_value_fmt} cart is still waiting for you. "
            "Let us know if you have any questions on specs, estimated shipping timelines, or payment options — we are here to help."
        ),
    },
    # Post-purchase cause-specific actions (strictly no unauthorized refunds, delivery guarantees, or discounts)
    "Delayed Order": {
        "department": "Logistics",
        "action": "Send proactive carrier tracking status and updated estimated transit timeline (subject to carrier confirmation).",
        "template": (
            "We noticed your order ({cart_value_fmt}) has experienced a carrier transit delay. "
            "Logistics is reviewing the latest tracking scan and will share an updated estimated delivery timeline shortly."
        ),
    },
    "Pending Refund": {
        "department": "Payment Operations",
        "action": "Escalate settlement check to Payment Operations and share bank processing status timeline (subject to eligibility).",
        "template": (
            "Our Payment Operations team is reviewing the settlement status of your refund request ({cart_value_fmt}). "
            "We will confirm the transaction reference and standard bank processing timeline once verified."
        ),
    },
    "Return Difficulty": {
        "department": "Customer Support",
        "action": "Provide guided return portal instructions and assign Customer Support specialist to assist with return eligibility & RMA steps.",
        "template": (
            "We saw you encountered trouble using our return portal for your {cart_value_fmt} order. "
            "A Customer Support specialist has been assigned to walk you through return eligibility and RMA submission."
        ),
    },
    "Damaged Product": {
        "department": "Logistics",
        "action": "Open Logistics transit-damage inspection review and request item/packaging photos for policy-compliant resolution.",
        "template": (
            "We are sorry to hear your {cart_value_fmt} delivery arrived damaged. "
            "Logistics has opened an inspection ticket — please share photos of the item and packaging so our team can review next steps under our return policy."
        ),
    },
    "Cancellation Concern": {
        "department": "Customer Support",
        "action": "Route to Customer Support for immediate warehouse dispatch-stage check and cancellation eligibility assistance.",
        "template": (
            "We received your cancellation inquiry for your {cart_value_fmt} order. "
            "Customer Support is checking current warehouse fulfillment status right away to confirm available options."
        ),
    },
}


def _priority_from_risk(risk_prob: float, severity: str) -> str:
    if severity == "Critical" or risk_prob >= 0.80:
        return "Critical"
    if severity == "High" or risk_prob >= 0.65:
        return "High"
    if risk_prob >= 0.35:
        return "Medium"
    return "Low"


def generate_customer_message(
    friction_type: str,
    session: Dict[str, Any],
    root_cause: str,
    api_key: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Generate a personalized customer assistance message via Gemini API if configured,
    falling back deterministically to cause-specific templates when unavailable.
    """
    spec = CAUSE_SPECIFIC_ACTIONS.get(friction_type, CAUSE_SPECIFIC_ACTIONS["General Checkout Hesitation"])
    cart_fmt = format_inr(float(session.get("cart_value", 0.0)))
    unexpected_fmt = format_inr(float(session.get("unexpected_fee_amount", 0.0)))
    fallback_msg = spec["template"].format(
        cart_value_fmt=cart_fmt,
        est_days=int(session.get("estimated_delivery_days", 3)),
        unexpected_fee_fmt=unexpected_fmt,
    )

    effective_key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
    if not effective_key:
        return fallback_msg, "Deterministic Template Fallback"

    prompt = (
        f"You are FrictionIQ, an Indian e-commerce customer recovery specialist.\n"
        f"Write a helpful, empathetic, cause-specific customer assistance message (max 75 words) in INR (₹).\n"
        f"STRICT POLICY: NEVER promise unauthorized refunds, fee waivers, discounts, or guaranteed delivery dates. Use ₹ (INR), never $ or USD.\n"
        f"- Detected friction: {friction_type}\n"
        f"- Root cause: {root_cause}\n"
        f"- Recommended action: {spec['action']}\n"
        f"- Cart/order value: {cart_fmt} ({CURRENCY_CODE})\n"
        f"- Customer feedback: {session.get('feedback_text', 'None')}\n"
        f"Do not use bracket placeholders."
    )
    try:
        from google import genai
        from google.genai import errors as genai_errors
        from google.genai import types as genai_types

        client = genai.Client(
            api_key=effective_key,
            http_options=genai_types.HttpOptions(timeout=12000),
        )
        candidate_models = list(dict.fromkeys([GEMINI_MODEL, "gemini-3.5-flash-lite"]))
        for model_name in candidate_models:
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                text = (resp.text or "").strip()
                if text:
                    return text, f"Gemini AI ({model_name})"
            except genai_errors.APIError as api_err:
                code = getattr(api_err, "code", None)
                logger.warning("Gemini API error (model=%s, code=%s); trying fallback.", model_name, code)
                if code in (400, 401, 403, 429):
                    # Invalid key or rate limit applies across models; fall back immediately
                    break
            except TimeoutError:
                logger.warning("Gemini API timeout (model=%s); falling back.", model_name)
                break
            except Exception as exc:
                logger.warning("Gemini request failed (%s); falling back.", type(exc).__name__)
                break
    except Exception as exc:
        logger.warning("Gemini client initialization failed (%s); using template fallback.", type(exc).__name__)

    return fallback_msg, "Deterministic Template Fallback"


def recommend_recovery_for_session(
    session: Dict[str, Any],
    use_gemini: bool = False,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Run multi-signal friction detection + cause-specific recovery recommendation + department routing."""
    det = detect_multi_signal_friction(session)
    ftype = det["primary_friction"]
    spec = CAUSE_SPECIFIC_ACTIONS.get(ftype, CAUSE_SPECIFIC_ACTIONS["General Checkout Hesitation"])
    risk_prob = float(session.get("predicted_risk_prob", 0.0))

    msg, msg_source = generate_customer_message(
        ftype,
        session,
        det["primary_root_cause"],
        api_key=(api_key if use_gemini else ""),
    )

    return {
        "friction_analysis": det,
        "recommended_action": spec["action"],
        "assigned_department": det["assigned_department"],
        "priority": _priority_from_risk(risk_prob, det["primary_severity"]),
        "customer_message": msg,
        "message_source": msg_source,
    }


def build_tickets_for_at_risk_sessions(df: pd.DataFrame, max_tickets: int = 120) -> List[Dict[str, Any]]:
    """Generate SQLite recovery tickets for top at-risk sessions with detected friction."""
    candidates = df[df["risk_tier"].isin(["High", "Medium"])].sort_values(
        by="revenue_exposure", ascending=False
    )

    tickets: List[Dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()
    for _, row in candidates.head(max_tickets).iterrows():
        s_dict = row.to_dict()
        rec = recommend_recovery_for_session(s_dict, use_gemini=False)
        tickets.append(
            {
                "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
                "session_id": str(row["session_id"]),
                "customer_id": str(row["customer_id"]),
                "priority": rec["priority"],
                "assigned_department": rec["assigned_department"],
                "primary_root_cause": rec["friction_analysis"]["primary_root_cause"],
                "recommended_action": rec["recommended_action"],
                "customer_message": rec["customer_message"],
                "message_source": rec["message_source"],
                "revenue_exposure": float(row["revenue_exposure"]),
                "status": "Open",
                "notes": "Auto-generated from synthetic batch scoring (simulated).",
                "is_simulated": 1,
                "created_at": now,
                "currency_code": CURRENCY_CODE,
            }
        )
    return tickets


def recommend_post_purchase_recovery(
    session: Dict[str, Any],
    use_gemini: bool = False,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Run post-purchase friction detection + policy-safe recovery recommendation."""
    det = detect_post_purchase_friction(session)
    ftype = det["primary_friction"]
    spec = CAUSE_SPECIFIC_ACTIONS.get(ftype, CAUSE_SPECIFIC_ACTIONS["Return Difficulty"])
    msg, msg_source = generate_customer_message(
        ftype,
        session,
        det["primary_root_cause"],
        api_key=(api_key if use_gemini else ""),
    )
    return {
        "friction_analysis": det,
        "recommended_action": spec["action"],
        "assigned_department": det["assigned_department"] or "Customer Support",
        "priority": "Critical" if det["primary_severity"] == "Critical" else "High",
        "customer_message": msg,
        "message_source": msg_source,
    }


def build_post_purchase_tickets(df: pd.DataFrame, max_tickets: int = 40) -> List[Dict[str, Any]]:
    """Generate simulated SQLite recovery tickets for completed orders experiencing post-purchase friction."""
    if "converted" not in df.columns:
        return []
    converted_df = df[df["converted"] == 1].copy()
    tickets: List[Dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()
    for _, row in converted_df.iterrows():
        s_dict = row.to_dict()
        det = detect_post_purchase_friction(s_dict)
        if not det["frictions"]:
            continue
        rec = recommend_post_purchase_recovery(s_dict, use_gemini=False)
        tickets.append(
            {
                "ticket_id": f"TKT-PP-{uuid.uuid4().hex[:6].upper()}",
                "session_id": str(row["session_id"]),
                "customer_id": str(row["customer_id"]),
                "priority": rec["priority"],
                "assigned_department": rec["assigned_department"],
                "primary_root_cause": det["primary_root_cause"],
                "recommended_action": rec["recommended_action"],
                "customer_message": rec["customer_message"],
                "message_source": rec["message_source"],
                "revenue_exposure": round(float(row["cart_value"]) * 0.35, 2),
                "status": "Open",
                "notes": "Post-purchase order friction ticket (simulated).",
                "is_simulated": 1,
                "created_at": now,
                "currency_code": CURRENCY_CODE,
            }
        )
        if len(tickets) >= max_tickets:
            break
    return tickets
