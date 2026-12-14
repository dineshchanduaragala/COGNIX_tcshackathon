import streamlit as st

from frictioniq.config import CURRENCY_CODE, GEMINI_API_KEY
from frictioniq.data_generator import generate_synthetic_sessions
from frictioniq.database import (
    init_db,
    load_sessions_df,
    load_tickets_df,
    migrate_usd_records_to_inr,
    save_sessions_df,
    update_session_predictions,
    upsert_recovery_tickets,
)
from frictioniq.friction_detector import detect_multi_signal_friction, detect_post_purchase_friction
from frictioniq.ml_predictor import predict_sessions_risk, train_random_forest_model
from frictioniq.recovery_engine import build_post_purchase_tickets, build_tickets_for_at_risk_sessions
from frictioniq.ui_pages import (
    render_enterprise_dashboard,
    render_journey_analysis,
    render_live_simulator,
    render_model_and_limitations,
    render_recovery_center,
)
import json

st.set_page_config(
    page_title="FrictionIQ – Customer Journey Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
div[data-testid="stMetric"] {
    background: rgba(128, 128, 128, 0.06);
    border: 1px solid rgba(128, 128, 128, 0.18);
    border-radius: 12px;
    padding: 0.9rem 1rem;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.85rem;
    opacity: 0.82;
}
div[data-testid="stMetricValue"] {
    font-size: 1.55rem;
    font-weight: 700;
}
button[data-baseweb="tab"] {
    font-weight: 600;
}
</style>
"""


@st.cache_resource(show_spinner="Initializing FrictionIQ AI models and 1,000 synthetic sessions...")
def bootstrap_platform(seed: int = 42, force_regenerate: bool = False):
    init_db()
    migrate_usd_records_to_inr()
    df = load_sessions_df()
    if df.empty or force_regenerate:
        df = generate_synthetic_sessions(num_sessions=1000, seed=seed)
        save_sessions_df(df)
    if "currency_code" not in df.columns:
        df["currency_code"] = CURRENCY_CODE

    model_bundle = train_random_forest_model(df, random_state=seed)
    scored_df = predict_sessions_risk(df, model_bundle)

    frictions_col = []
    causes_col = []
    depts_col = []
    pp_frictions_col = []
    pp_depts_col = []

    # Preserve existing sessions; if legacy DB had no post-purchase signals seeded yet, enrich deterministically
    has_any_pp = (
        "post_purchase_issue_type" in scored_df.columns
        and (scored_df["post_purchase_issue_type"] != "None").any()
    )
    if not has_any_pp:
        fresh_df = generate_synthetic_sessions(num_sessions=len(scored_df), seed=seed)
        pp_cols = [
            "post_purchase_issue_type",
            "order_delay_days",
            "refund_pending_days",
            "return_attempts",
            "damage_reported",
            "cancellation_requested",
        ]
        for col in pp_cols:
            if col in fresh_df.columns:
                # Only attach post-purchase issues onto converted orders in existing DB
                scored_df[col] = [
                    fresh_df[col].iloc[i] if int(scored_df["converted"].iloc[i]) == 1 else (0 if col != "post_purchase_issue_type" else "None")
                    for i in range(len(scored_df))
                ]

    for _, row in scored_df.iterrows():
        r_dict = row.to_dict()
        det = detect_multi_signal_friction(r_dict)
        frictions_col.append(json.dumps(det["frictions"]))
        causes_col.append(det["primary_root_cause"])
        depts_col.append(det["assigned_department"])

        pp_det = detect_post_purchase_friction(r_dict)
        pp_frictions_col.append(json.dumps(pp_det["frictions"]))
        pp_depts_col.append(pp_det["assigned_department"])

    scored_df["detected_frictions_json"] = frictions_col
    scored_df["primary_root_cause"] = causes_col
    scored_df["assigned_department"] = depts_col
    scored_df["post_purchase_frictions_json"] = pp_frictions_col
    scored_df["post_purchase_department"] = pp_depts_col
    update_session_predictions(scored_df)

    existing_tickets = load_tickets_df()
    if existing_tickets.empty or force_regenerate:
        tickets = build_tickets_for_at_risk_sessions(scored_df, max_tickets=120)
        pp_tickets = build_post_purchase_tickets(scored_df, max_tickets=35)
        upsert_recovery_tickets(tickets + pp_tickets, replace=True)
    elif not existing_tickets["ticket_id"].str.startswith("TKT-PP-").any():
        pp_tickets = build_post_purchase_tickets(scored_df, max_tickets=35)
        upsert_recovery_tickets(pp_tickets, replace=False)

    return model_bundle


def reseed_and_retrain(seed: int) -> None:
    bootstrap_platform.clear()
    bootstrap_platform(seed=seed, force_regenerate=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    try:
        model_bundle = bootstrap_platform(seed=42, force_regenerate=False)
        sessions_df = load_sessions_df()
        tickets_df = load_tickets_df()
    except Exception as exc:
        st.error(f"Startup error while initializing FrictionIQ: {exc}")
        return

    with st.sidebar:
        st.markdown("## ⚡ FrictionIQ")
        st.caption("AI Customer Journey Intelligence & Recovery")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Enterprise Dashboard",
                "Customer Journey Analysis",
                "Live Friction Simulator",
                "Recovery Center",
                "ML Model & Limitations",
            ],
        )

        st.divider()
        with st.expander("Optional Gemini AI Settings"):
            custom_key = st.text_input(
                "Gemini API Key",
                value=GEMINI_API_KEY,
                type="password",
                help="Optional. Falls back deterministically to cause-specific templates when blank.",
            )
        st.caption(f"Data: Synthetic ({len(sessions_df):,} sessions) | Store: SQLite | Model: Random Forest")

    effective_key = custom_key if custom_key else GEMINI_API_KEY

    if page == "Enterprise Dashboard":
        render_enterprise_dashboard(sessions_df, tickets_df)
    elif page == "Customer Journey Analysis":
        render_journey_analysis(sessions_df, effective_key)
    elif page == "Live Friction Simulator":
        render_live_simulator(model_bundle, effective_key)
    elif page == "Recovery Center":
        render_recovery_center()
    elif page == "ML Model & Limitations":
        render_model_and_limitations(model_bundle, reseed_and_retrain)


if __name__ == "__main__":
    main()
