import json
import uuid
from datetime import datetime, timezone
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frictioniq.config import CURRENCY_CODE, DEPARTMENTS, TICKET_STATUSES, format_inr
from frictioniq.database import (
    compute_department_intelligence,
    compute_recovery_impact_analytics,
    load_tickets_df,
    update_ticket_status,
    upsert_recovery_tickets,
)
from frictioniq.ml_predictor import predict_single_session
from frictioniq.recovery_engine import recommend_post_purchase_recovery, recommend_recovery_for_session


def _extract_primary_friction_col(df: pd.DataFrame) -> pd.Series:
    labels = []
    for raw in df["detected_frictions_json"]:
        try:
            items = json.loads(raw) if raw else []
            labels.append(items[0]["friction_type"] if items else "No Major Friction")
        except Exception:
            labels.append("No Major Friction")
    return pd.Series(labels, index=df.index)


def _clean_plotly(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
    )
    return fig


def render_enterprise_dashboard(df: pd.DataFrame, tickets_df: pd.DataFrame) -> None:
    st.title("FrictionIQ — Executive Overview")
    total_sessions = len(df)
    st.caption(
        f"Synthetic Prototype ({total_sessions:,} sessions, simulated recovery actions) · "
        "Revenue Exposure = Cart Value × Predicted Abandonment Probability"
    )

    aband_rate = float(df["abandoned"].mean() * 100.0)
    conv_rate = float(df["converted"].mean() * 100.0)
    at_risk_customers = int(df[df["risk_tier"].isin(["High", "Medium"])]["customer_id"].nunique())
    revenue_exposure = float(df["revenue_exposure"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Sessions", f"{total_sessions:,}")
    k2.metric("Conversion Rate", f"{conv_rate:.1f}%")
    k3.metric("Abandonment Rate", f"{aband_rate:.1f}%")
    k4.metric("At-Risk Customers", f"{at_risk_customers:,}")
    k5.metric(f"Revenue Exposure ({CURRENCY_CODE})", format_inr(revenue_exposure, 0))

    st.write("")
    tab_overview, tab_risk_dept, tab_post = st.tabs(
        ["Overview (Funnel & Friction)", "Risk & Department Load", "Post-Purchase Issues"]
    )

    with tab_overview:
        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Journey Conversion Funnel")
            stage_order = ["Discovery", "Product View", "Cart", "Checkout", "Payment", "Completed"]
            stage_rank = {s: i for i, s in enumerate(stage_order)}
            ranks = df["stage_reached"].map(lambda x: stage_rank.get(x, 0))
            funnel_counts = [int((ranks >= i).sum()) for i in range(len(stage_order))]
            fig_funnel = go.Figure(
                go.Funnel(
                    y=stage_order,
                    x=funnel_counts,
                    textinfo="value+percent initial",
                    marker={"color": ["#1d4ed8", "#2563eb", "#3b82f6", "#f59e0b", "#ef4444", "#10b981"]},
                )
            )
            st.plotly_chart(_clean_plotly(fig_funnel, 360), width="stretch")

        with col_r:
            st.subheader("Top Friction Drivers")
            primary_f = _extract_primary_friction_col(df)
            f_counts = primary_f[primary_f != "No Major Friction"].value_counts().reset_index()
            f_counts.columns = ["Friction Type", "Sessions"]
            if not f_counts.empty:
                fig_fric = px.bar(
                    f_counts.sort_values("Sessions", ascending=True),
                    x="Sessions",
                    y="Friction Type",
                    orientation="h",
                    text="Sessions",
                    color="Sessions",
                    color_continuous_scale="Tealgrn",
                )
                fig_fric.update_coloraxes(showscale=False)
                st.plotly_chart(_clean_plotly(fig_fric, 360), width="stretch")
            else:
                st.info("No friction signals detected.")

    with tab_risk_dept:
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.subheader("Revenue Exposure by Risk Tier (₹)")
            tier_df = (
                df.groupby("risk_tier", as_index=False)
                .agg(sessions=("session_id", "count"), exposure=("revenue_exposure", "sum"))
            )
            tier_df["exposure_lbl"] = tier_df["exposure"].map(lambda v: format_inr(v, 0))
            fig_tier = px.bar(
                tier_df,
                x="risk_tier",
                y="exposure",
                color="risk_tier",
                text="exposure_lbl",
                color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"},
                labels={"risk_tier": "Risk Tier", "exposure": "Revenue Exposure (₹)"},
            )
            fig_tier.update_yaxes(tickprefix="₹")
            fig_tier.update_traces(hovertemplate="Risk Tier: %{x}<br>Revenue Exposure: %{text}<extra></extra>")
            fig_tier.update_layout(showlegend=False)
            st.plotly_chart(_clean_plotly(fig_tier, 340), width="stretch")

        with col_b2:
            st.subheader("Ticket Load by Department")
            if not tickets_df.empty:
                dept_df = (
                    tickets_df.groupby("assigned_department", as_index=False)
                    .agg(tickets=("ticket_id", "count"), exposure=("revenue_exposure", "sum"))
                    .sort_values("exposure", ascending=False)
                )
                dept_df["exposure_lbl"] = dept_df["exposure"].map(lambda v: format_inr(v, 0))
                fig_dept = px.bar(
                    dept_df,
                    x="assigned_department",
                    y="tickets",
                    color="exposure",
                    text="tickets",
                    custom_data=["exposure_lbl"],
                    color_continuous_scale="Blues",
                    labels={"assigned_department": "Department", "tickets": "Tickets", "exposure": "Exposure (₹)"},
                )
                fig_dept.update_coloraxes(showscale=False)
                fig_dept.update_traces(hovertemplate="Department: %{x}<br>Tickets: %{y}<br>Exposure: %{customdata[0]}<extra></extra>")
                st.plotly_chart(_clean_plotly(fig_dept, 340), width="stretch")
            else:
                st.info("No recovery tickets generated yet.")

    with tab_post:
        st.caption("Isolated from pre-abandonment ML prediction — applies only to completed orders.")
        if "post_purchase_issue_type" in df.columns:
            pp_df = df[(df["converted"] == 1) & (df["post_purchase_issue_type"] != "None")]
            if not pp_df.empty:
                pp_counts = (
                    pp_df.groupby(["post_purchase_issue_type", "post_purchase_department"], as_index=False)
                    .agg(orders=("session_id", "count"), order_value=("cart_value", "sum"))
                )
                pp_counts["Order Value (₹)"] = pp_counts["order_value"].map(lambda v: format_inr(v, 0))
                c_pp1, c_pp2 = st.columns([1.2, 1])
                with c_pp1:
                    fig_pp = px.bar(
                        pp_counts.sort_values("orders", ascending=True),
                        x="orders",
                        y="post_purchase_issue_type",
                        color="post_purchase_department",
                        orientation="h",
                        text="orders",
                        custom_data=["Order Value (₹)"],
                        labels={"post_purchase_issue_type": "Post-Purchase Issue", "orders": "Orders Affected", "post_purchase_department": "Department"},
                    )
                    fig_pp.update_traces(hovertemplate="%{y}<br>Orders: %{x}<br>Order Value: %{customdata[0]}<extra></extra>")
                    st.plotly_chart(_clean_plotly(fig_pp, 300), width="stretch")
                with c_pp2:
                    st.dataframe(
                        pp_counts[["post_purchase_issue_type", "post_purchase_department", "orders", "Order Value (₹)"]],
                        width="stretch",
                        height=280,
                    )
            else:
                st.success("No post-purchase issues detected on completed orders.")


def render_journey_analysis(df: pd.DataFrame, gemini_key: str) -> None:
    st.title("Customer Journey Analysis")
    st.caption("Inspect session events, Friction DNA, Random Forest risk scores, post-purchase issues, and recovery actions.")

    tab_pre, tab_post = st.tabs(["Pre-Purchase & Friction DNA", "Post-Purchase Friction Analysis"])

    with tab_pre:
        work = df.copy()
        work["primary_friction"] = _extract_primary_friction_col(work)

        f1, f2, f3, f4 = st.columns(4)
        search_txt = f1.text_input("Search Session / Customer ID")
        tier_sel = f2.selectbox("Risk Tier", ["All", "High", "Medium", "Low"])
        fric_sel = f3.selectbox("Primary Friction", ["All"] + sorted(work["primary_friction"].unique().tolist()))
        dept_sel = f4.selectbox("Department", ["All"] + DEPARTMENTS)

        if search_txt:
            q = search_txt.strip().lower()
            work = work[
                work["session_id"].str.lower().str.contains(q)
                | work["customer_id"].str.lower().str.contains(q)
            ]
        if tier_sel != "All":
            work = work[work["risk_tier"] == tier_sel]
        if fric_sel != "All":
            work = work[work["primary_friction"] == fric_sel]
        if dept_sel != "All":
            work = work[work["assigned_department"] == dept_sel]

        if work.empty:
            st.warning("No customer journeys match the selected filters.")
        else:
            sorted_work = work.sort_values("revenue_exposure", ascending=False)
            top_col1, top_col2 = st.columns([1.8, 1.2])
            sel_sid = top_col1.selectbox(
                "Select Session to Inspect",
                sorted_work["session_id"].tolist(),
            )
            use_gem = top_col2.checkbox(
                "Use Gemini AI for Recovery Message (auto-fallback if no key)",
                value=bool(gemini_key),
            )
            row = sorted_work[sorted_work["session_id"] == sel_sid].iloc[0].to_dict()

            rec = recommend_recovery_for_session(row, use_gemini=use_gem, api_key=gemini_key)
            det = rec["friction_analysis"]

            # Highlighted Policy-Safe Recovery Recommendation at the top of the page
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(59, 130, 246, 0.10));
                    border-left: 5px solid #10b981;
                    border-radius: 10px;
                    padding: 1rem 1.25rem;
                    margin: 0.4rem 0 0.85rem 0;
                ">
                    <div style="font-size: 1.08rem; font-weight: 700; margin-bottom: 0.35rem;">
                        🛡️ Policy-Safe Recovery Recommendation
                    </div>
                    <div style="margin-bottom: 0.45rem;">
                        <mark style="background:#fef08a;color:#111827;padding:2px 7px;border-radius:6px;font-weight:700;">
                            Priority: {rec['priority']}
                        </mark>
                        &nbsp;
                        <mark style="background:#bfdbfe;color:#111827;padding:2px 7px;border-radius:6px;font-weight:700;">
                            Department: {rec['assigned_department']}
                        </mark>
                        &nbsp;
                        <mark style="background:#e9d5ff;color:#111827;padding:2px 7px;border-radius:6px;font-weight:700;">
                            Source: {rec['message_source']}
                        </mark>
                    </div>
                    <div style="font-size: 0.98rem; line-height: 1.5;">
                        <strong>Recommended Action:</strong>
                        <mark style="background:#bbf7d0;color:#064e3b;padding:2px 6px;border-radius:5px;font-weight:600;">
                            {rec['recommended_action']}
                        </mark>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            msg_col, btn_col = st.columns([3, 1])
            with msg_col:
                st.text_area("Customer Assistance Message", value=rec["customer_message"], height=90, key=f"msg_{sel_sid}")
            with btn_col:
                st.write("")
                st.write("")
                if st.button("Create SQLite Recovery Ticket", type="primary", width="stretch"):
                    now = datetime.now(timezone.utc).isoformat()
                    ticket = {
                        "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
                        "session_id": row["session_id"],
                        "customer_id": row["customer_id"],
                        "priority": rec["priority"],
                        "assigned_department": rec["assigned_department"],
                        "primary_root_cause": det["primary_root_cause"],
                        "recommended_action": rec["recommended_action"],
                        "customer_message": rec["customer_message"],
                        "message_source": rec["message_source"],
                        "revenue_exposure": float(row["revenue_exposure"]),
                        "status": "Open",
                        "notes": "Created from Customer Journey Analysis.",
                        "is_simulated": 1,
                        "created_at": now,
                    }
                    upsert_recovery_tickets([ticket], replace=False)
                    st.success(f"Created ticket `{ticket['ticket_id']}` → **{ticket['assigned_department']}**!")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Customer (Anonymized)", row["customer_id"])
            m2.metric("Cart Value", format_inr(row["cart_value"]))
            m3.metric("Abandonment Risk", f"{row['predicted_risk_prob']:.1%} ({row['risk_tier']})")
            m4.metric("Revenue Exposure", format_inr(row["revenue_exposure"]))
            m5.metric("Assigned Dept", row["assigned_department"])

            # Friction DNA Visualization
            st.subheader("Friction DNA Profile")
            dna_cols = st.columns([1.2, 1])
            with dna_cols[0]:
                if det["frictions"]:
                    dna_df = pd.DataFrame(
                        [
                            {
                                "Category": f["friction_type"],
                                "Severity Score": f["score"],
                                "Severity": f["severity"],
                                "Rank": "Primary" if i == 0 else ("Secondary" if i == 1 else f"Signal #{i+1}"),
                                "Evidence": "; ".join(f["evidence"]),
                            }
                            for i, f in enumerate(det["frictions"])
                        ]
                    )
                    fig_dna = px.bar(
                        dna_df.sort_values("Severity Score", ascending=True),
                        x="Severity Score",
                        y="Category",
                        color="Rank",
                        orientation="h",
                        text="Severity Score",
                        range_x=[0, 1.05],
                        color_discrete_map={"Primary": "#ef4444", "Secondary": "#f59e0b"},
                        title=f"Multi-Friction DNA — Primary: {det['primary_friction']} | Secondary: {det['secondary_friction']}",
                    )
                    fig_dna.update_layout(height=280, margin=dict(l=10, r=10, t=35, b=10))
                    st.plotly_chart(fig_dna, width="stretch")
                else:
                    st.success("Clean Friction DNA: no multi-signal friction categories triggered.")
            with dna_cols[1]:
                st.markdown(f"**Primary Friction:** `{det['primary_friction']}` ({det['primary_severity']})")
                st.markdown(f"**Secondary Friction:** `{det['secondary_friction']}`")
                st.error(f"**Likely Root Cause:** {det['primary_root_cause']}")
                if det["frictions"]:
                    for i, f in enumerate(det["frictions"]):
                        role = "Primary" if i == 0 else ("Secondary" if i == 1 else "Additional")
                        st.markdown(f"- **[{role}] {f['friction_type']} (score={f['score']}):** {'; '.join(f['evidence'])}")

            c_left, c_right = st.columns([1.1, 1])
            with c_left:
                st.subheader("Session Event Timeline")
                events = json.loads(row["events_json"])
                st.dataframe(pd.DataFrame(events), width="stretch", height=240)
            with c_right:
                st.subheader("Filtered Sessions Explorer")
                display_cols = [
                    "session_id",
                    "stage_reached",
                    "cart_value",
                    "predicted_risk_prob",
                    "risk_tier",
                    "revenue_exposure",
                    "primary_friction",
                    "assigned_department",
                ]
                st.dataframe(
                    sorted_work[display_cols].head(250),
                    column_config={
                        "cart_value": st.column_config.NumberColumn("Cart Value (₹)", format="₹%.2f"),
                        "revenue_exposure": st.column_config.NumberColumn("Exposure (₹)", format="₹%.2f"),
                    },
                    width="stretch",
                    height=240,
                )
                if row.get("feedback_text"):
                    st.caption(f"Customer Feedback (Sentiment {row['feedback_sentiment_score']:+.2f}): \"{row['feedback_text']}\"")

    with tab_post:
        st.subheader("Post-Purchase Order Friction (Isolated from Abandonment Prediction)")
        pp_orders = df[df["converted"] == 1].copy()
        if "post_purchase_issue_type" in pp_orders.columns:
            issue_filter = st.selectbox(
                "Filter Post-Purchase Issue",
                ["All Issues", "Delayed Order", "Pending Refund", "Return Difficulty", "Damaged Product", "Cancellation Concern"],
            )
            pp_active = pp_orders[pp_orders["post_purchase_issue_type"] != "None"]
            if issue_filter != "All Issues":
                pp_active = pp_active[pp_active["post_purchase_issue_type"] == issue_filter]

            if pp_active.empty:
                st.info("No post-purchase issues match this filter.")
            else:
                st.dataframe(
                    pp_active[
                        [
                            "session_id",
                            "customer_id",
                            "cart_value",
                            "post_purchase_issue_type",
                            "order_delay_days",
                            "refund_pending_days",
                            "return_attempts",
                            "damage_reported",
                            "cancellation_requested",
                            "post_purchase_department",
                        ]
                    ].head(150),
                    column_config={
                        "cart_value": st.column_config.NumberColumn("Order Value (₹)", format="₹%.2f"),
                    },
                    width="stretch",
                    height=250,
                )
                sel_pp_sid = st.selectbox("Inspect Completed Order Session", pp_active["session_id"].tolist())
                pp_row = pp_active[pp_active["session_id"] == sel_pp_sid].iloc[0].to_dict()
                pp_rec = recommend_post_purchase_recovery(pp_row, use_gemini=bool(gemini_key), api_key=gemini_key)
                pp_det = pp_rec["friction_analysis"]

                st.markdown(
                    f"**Primary Issue:** `{pp_det['primary_friction']}` | **Severity:** `{pp_det['primary_severity']}` | "
                    f"**Department:** `{pp_rec['assigned_department']}`"
                )
                st.warning(f"**Root Cause:** {pp_det['primary_root_cause']} — Evidence: {'; '.join(pp_det['supporting_evidence'])}")
                st.success(f"**Policy-Safe Action:** {pp_rec['recommended_action']}")
                st.text_area("Post-Purchase Assistance Draft", value=pp_rec["customer_message"], height=95, key=f"pp_msg_{sel_pp_sid}")
                if st.button("Create Post-Purchase SQLite Ticket", key=f"pp_btn_{sel_pp_sid}"):
                    now = datetime.now(timezone.utc).isoformat()
                    tkt = {
                        "ticket_id": f"TKT-PP-{uuid.uuid4().hex[:6].upper()}",
                        "session_id": pp_row["session_id"],
                        "customer_id": pp_row["customer_id"],
                        "priority": pp_rec["priority"],
                        "assigned_department": pp_rec["assigned_department"],
                        "primary_root_cause": pp_det["primary_root_cause"],
                        "recommended_action": pp_rec["recommended_action"],
                        "customer_message": pp_rec["customer_message"],
                        "message_source": pp_rec["message_source"],
                        "revenue_exposure": round(float(pp_row["cart_value"]) * 0.35, 2),
                        "status": "Open",
                        "notes": "Post-purchase ticket created from Journey Analysis.",
                        "is_simulated": 1,
                        "created_at": now,
                    }
                    upsert_recovery_tickets([tkt], replace=False)
                    st.success(f"Created post-purchase ticket `{tkt['ticket_id']}` for **{tkt['assigned_department']}**!")


def render_live_simulator(model_bundle: dict, gemini_key: str) -> None:
    st.title("Interactive Live Friction Simulator")
    st.caption("Modify live session signals to test Random Forest risk prediction, revenue exposure, department routing, and recovery messaging.")

    col_in, col_out = st.columns([1.1, 1.2])

    with col_in:
        st.subheader("Adjust Customer Session Signals")
        cart_value = st.slider("Cart Value (₹)", 500.0, 80000.0, 6500.0, 250.0)
        c1, c2 = st.columns(2)
        pay_fails = c1.slider("Payment Failures", 0, 5, 1)
        pay_retries = c2.slider("Payment Retries", 0, 5, 1)

        c3, c4 = st.columns(2)
        deliv_checks = c3.slider("Delivery Uncertainty (ETA Checks)", 0, 8, 1)
        est_days = c4.slider("Estimated Delivery Days", 1, 14, 3)

        c5, c6 = st.columns(2)
        unexpected_fee = c5.slider("Unexpected Charges (₹)", 0.0, 2500.0, 0.0, 50.0)
        coupon_failed = c6.slider("Failed Promo Attempts", 0, 5, 0)

        c7, c8 = st.columns(2)
        clarity_score = c7.slider("Product Info Clarity Score", 0.1, 1.0, 0.80, 0.05)
        spec_clicks = c8.slider("Spec / FAQ Clicks", 0, 10, 1)

        c9, c10 = st.columns(2)
        rec_rel = c9.slider("Recommendation Relevance", 0.1, 1.0, 0.75, 0.05)
        page_load_ms = c10.slider("Page Load Latency (ms)", 200, 4500, 550, 50)

        fb_sent = st.slider("Customer Feedback Sentiment (-1.0 to +1.0)", -1.0, 1.0, 0.0, 0.05)
        fb_text = st.text_input("Customer Feedback Text", value="Card declined once during checkout.")
        is_mobile = st.checkbox("Mobile Session", value=True)
        is_new = st.checkbox("New Customer", value=False)
        use_gemini = st.checkbox("Generate Message with Gemini API (fallback if unavailable)", value=bool(gemini_key))

    sim_session = {
        "session_id": f"SIM-{uuid.uuid4().hex[:6].upper()}",
        "customer_id": "CUST-SIM-DEMO",
        "cart_value": float(cart_value),
        "payment_failure_count": int(pay_fails),
        "payment_retry_count": int(pay_retries),
        "delivery_checks": int(deliv_checks),
        "estimated_delivery_days": int(est_days),
        "shipping_fee": 149.0 if unexpected_fee > 0 or est_days >= 6 else 0.0,
        "unexpected_fee_amount": float(unexpected_fee),
        "product_clarity_score": float(clarity_score),
        "spec_faq_clicks": int(spec_clicks),
        "comparison_count": 3 if clarity_score < 0.6 else 1,
        "recommendation_relevance_score": float(rec_rel),
        "recommendation_clicks": 3 if rec_rel < 0.5 else 1,
        "coupon_attempts": max(coupon_failed, 1 if unexpected_fee > 0 else 0),
        "coupon_failed_count": int(coupon_failed),
        "page_load_ms": float(page_load_ms),
        "checkout_duration_sec": 135.0 if (pay_fails > 0 or page_load_ms > 1500) else 65.0,
        "is_mobile": int(is_mobile),
        "is_new_customer": int(is_new),
        "feedback_sentiment_score": float(fb_sent),
        "feedback_text": fb_text,
        "stage_reached": "Payment" if pay_fails > 0 else "Checkout",
    }

    pred = predict_single_session(sim_session, model_bundle)
    sim_session.update(pred)
    rec = recommend_recovery_for_session(sim_session, use_gemini=use_gemini, api_key=gemini_key)
    det = rec["friction_analysis"]

    with col_out:
        st.subheader("Real-Time Intelligence Output")
        m1, m2, m3 = st.columns(3)
        m1.metric("Abandonment Risk", f"{pred['predicted_risk_prob']:.1%}")
        m2.metric("Risk Tier", pred["risk_tier"])
        m3.metric("Revenue Exposure", format_inr(pred["revenue_exposure"]))

        st.markdown(f"**Assigned Department:** `{rec['assigned_department']}` | **Ticket Priority:** `{rec['priority']}`")
        st.warning(f"**Primary Root Cause:** {det['primary_root_cause']}")

        if det["frictions"]:
            st.write("**Detected Multi-Signal Frictions:**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Friction": f["friction_type"],
                            "Severity": f["severity"],
                            "Stage": f["stage"],
                            "Evidence": "; ".join(f["evidence"]),
                        }
                        for f in det["frictions"]
                    ]
                ),
                width="stretch",
            )

        st.success(f"**Cause-Specific Recommendation:** {rec['recommended_action']}")
        st.caption(f"Message generated via: {rec['message_source']}")
        st.text_area("Customer Assistance Message", value=rec["customer_message"], height=110)

        if st.button("Save Simulated Scenario as Recovery Ticket", type="primary"):
            now = datetime.now(timezone.utc).isoformat()
            tkt = {
                "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
                "session_id": sim_session["session_id"],
                "customer_id": sim_session["customer_id"],
                "priority": rec["priority"],
                "assigned_department": rec["assigned_department"],
                "primary_root_cause": det["primary_root_cause"],
                "recommended_action": rec["recommended_action"],
                "customer_message": rec["customer_message"],
                "message_source": rec["message_source"],
                "revenue_exposure": float(pred["revenue_exposure"]),
                "status": "Open",
                "notes": "Created from Interactive Live Simulator.",
                "is_simulated": 1,
                "created_at": now,
            }
            upsert_recovery_tickets([tkt], replace=False)
            st.success(f"Saved ticket `{tkt['ticket_id']}` to SQLite Recovery Center!")

    st.divider()
    st.subheader("Recovery What-If Simulator (Counterfactual Risk Reduction)")
    st.info(
        "**Simulated Predictions Notice:** Adjusting these toggles recalculates abandonment probability using the "
        "trained Random Forest model under counterfactual inputs. Values represent simulated model predictions, **not proven causal effects**."
    )
    w1, w2, w3 = st.columns(3)
    fix_payment = w1.checkbox("Resolve Payment Failures & Latency", value=pay_fails > 0)
    fix_delivery = w1.checkbox("Resolve Delivery Uncertainty", value=deliv_checks >= 2 or est_days >= 6)
    fix_charges = w2.checkbox("Resolve Unexpected Charges / Promo Errors", value=unexpected_fee > 0 or coupon_failed > 0)
    fix_clarity = w2.checkbox("Improve Product Information Clarity", value=clarity_score < 0.65)
    fix_recs = w3.checkbox("Improve Recommendation Relevance", value=rec_rel < 0.50)
    fix_feedback = w3.checkbox("Address Negative Feedback Sentiment", value=fb_sent < 0.0)

    whatif_session = sim_session.copy()
    if fix_payment:
        whatif_session["payment_failure_count"] = 0
        whatif_session["payment_retry_count"] = 0
        whatif_session["page_load_ms"] = 420.0
        whatif_session["checkout_duration_sec"] = 60.0
    if fix_delivery:
        whatif_session["delivery_checks"] = 1
        whatif_session["estimated_delivery_days"] = 3
    if fix_charges:
        whatif_session["unexpected_fee_amount"] = 0.0
        whatif_session["shipping_fee"] = 0.0
        whatif_session["coupon_failed_count"] = 0
    if fix_clarity:
        whatif_session["product_clarity_score"] = 0.90
        whatif_session["spec_faq_clicks"] = 1
        whatif_session["comparison_count"] = 1
    if fix_recs:
        whatif_session["recommendation_relevance_score"] = 0.88
        whatif_session["recommendation_clicks"] = 1
    if fix_feedback:
        whatif_session["feedback_sentiment_score"] = 0.45

    after_pred = predict_single_session(whatif_session, model_bundle)
    risk_reduction_pts = round((pred["predicted_risk_prob"] - after_pred["predicted_risk_prob"]) * 100.0, 2)
    exposure_reduction = round(pred["revenue_exposure"] - after_pred["revenue_exposure"], 2)

    wc1, wc2, wc3, wc4 = st.columns(4)
    wc1.metric("Before Risk", f"{pred['predicted_risk_prob']:.1%} ({pred['risk_tier']})")
    wc2.metric("After Risk (Simulated)", f"{after_pred['predicted_risk_prob']:.1%} ({after_pred['risk_tier']})", delta=f"{-risk_reduction_pts:+.1f} pts")
    wc3.metric("Before Exposure", format_inr(pred["revenue_exposure"]))
    wc4.metric(
        "After Exposure (Simulated)",
        format_inr(after_pred["revenue_exposure"]),
        delta=f"-{format_inr(abs(exposure_reduction))} reduced" if exposure_reduction >= 0 else f"+{format_inr(abs(exposure_reduction))}",
    )


def render_recovery_center() -> None:
    st.title("Recovery Center, Department Intelligence & Impact Analytics")
    st.info("**Simulated Actions Notice:** Tickets, resolution rates, and recovered revenue are calculated dynamically from SQLite (`data/frictioniq.db`) with session-level deduplication so multiple tickets on the same session never double-count revenue.")

    impact = compute_recovery_impact_analytics()
    dept_intel_df = compute_department_intelligence()

    st.subheader(f"Recovery Impact Analytics ({CURRENCY_CODE}, Session-Deduplicated)")
    ic1, ic2, ic3, ic4, ic5 = st.columns(5)
    ic1.metric("Tickets / Unique Sessions", f"{impact['total_tickets']} / {impact['unique_ticketed_sessions']}")
    ic2.metric("Resolution Rate", f"{impact['resolution_rate_pct']:.1f}%")
    ic3.metric("Recovery Rate (Simulated)", f"{impact['recovery_rate_pct']:.1f}%")
    ic4.metric("Simulated Recovered Rev", format_inr(impact["simulated_recovered_revenue"]))
    ic5.metric("Remaining Ticketed Exposure", format_inr(impact["remaining_ticketed_exposure"]))

    tab_queue, tab_dept = st.tabs(["Recovery Ticket Queue", "Department Intelligence"])

    with tab_dept:
        st.subheader("Department-Wise Ticket Resolution & Recurring Friction")
        st.dataframe(dept_intel_df, width="stretch")
        fig_di = px.bar(
            dept_intel_df,
            x="Department",
            y=["Pending Tickets", "Resolved Tickets"],
            barmode="stack",
            title="Department Workload: Pending vs Resolved Tickets",
            color_discrete_map={"Pending Tickets": "#f59e0b", "Resolved Tickets": "#10b981"},
        )
        fig_di.update_layout(height=340)
        st.plotly_chart(fig_di, width="stretch")

    with tab_queue:
        tickets_df = load_tickets_df()
        if tickets_df.empty:
            st.warning("No recovery tickets found in SQLite.")
            return

        f1, f2, f3 = st.columns(3)
        dept_f = f1.selectbox("Filter Department", ["All"] + DEPARTMENTS)
        prio_f = f2.selectbox("Filter Priority", ["All", "Critical", "High", "Medium", "Low"])
        stat_f = f3.selectbox("Filter Status", ["All"] + TICKET_STATUSES)

        filtered = tickets_df.copy()
        if dept_f != "All":
            filtered = filtered[filtered["assigned_department"] == dept_f]
        if prio_f != "All":
            filtered = filtered[filtered["priority"] == prio_f]
        if stat_f != "All":
            filtered = filtered[filtered["status"] == stat_f]

        st.dataframe(
            filtered[["ticket_id", "session_id", "priority", "assigned_department", "revenue_exposure", "status", "primary_root_cause"]],
            column_config={
                "revenue_exposure": st.column_config.NumberColumn("Revenue Exposure (₹)", format="₹%.2f"),
            },
            width="stretch",
            height=270,
        )

        if filtered.empty:
            return

        st.divider()
        sel_tid = st.selectbox("Select Ticket ID to Manage", filtered["ticket_id"].tolist())
        t_row = filtered[filtered["ticket_id"] == sel_tid].iloc[0]

        st.markdown(
            f"**Session:** `{t_row['session_id']}` | **Department:** `{t_row['assigned_department']}` | "
            f"**Priority:** `{t_row['priority']}` | **Exposure:** `{format_inr(t_row['revenue_exposure'])}`"
        )
        st.write(f"**Recommended Action:** {t_row['recommended_action']}")
        st.text_area("Customer Message", value=t_row["customer_message"], height=95, disabled=True)

        u1, u2 = st.columns(2)
        cur_idx = TICKET_STATUSES.index(t_row["status"]) if t_row["status"] in TICKET_STATUSES else 0
        new_status = u1.selectbox("Update Status", TICKET_STATUSES, index=cur_idx)
        new_notes = u2.text_input("Department Resolution Notes", value=str(t_row["notes"] or ""))

        b1, b2 = st.columns([1, 2])
        if b1.button("Save Ticket Update", type="primary"):
            update_ticket_status(sel_tid, new_status, new_notes)
            st.success(f"Ticket `{sel_tid}` updated to `{new_status}`.")
            st.rerun()

        b2.download_button(
            "Download Recovery Tickets CSV",
            data=filtered.to_csv(index=False),
            file_name="frictioniq_recovery_tickets.csv",
            mime="text/csv",
        )


def render_model_and_limitations(model_bundle: dict, on_reseed_callback) -> None:
    st.title("ML Model Metrics, Leakage Controls & Limitations")

    m = model_bundle["metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Train / Test Rows", f"{m['train_rows']} / {m['test_rows']}")
    k2.metric("Precision", f"{m['precision']:.3f}")
    k3.metric("Recall", f"{m['recall']:.3f}")
    k4.metric("F1-Score", f"{m['f1_score']:.3f}")
    k5.metric("ROC-AUC", f"{m['roc_auc']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Random Forest Feature Importances")
        imp_df = pd.DataFrame(model_bundle["feature_importances"]).sort_values("importance", ascending=True)
        fig = px.bar(imp_df, x="importance", y="feature", orientation="h", text="importance")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("Test Set Confusion Matrix")
        cm = m["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred Converted (0)", "Pred Abandoned (1)"],
            y=["Actual Converted (0)", "Actual Abandoned (1)"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=360)
        st.plotly_chart(fig_cm, width="stretch")

    st.divider()
    st.subheader("Data Integrity & Model Limitations")
    st.warning(
        "**Important Prototype Disclosures:**\n"
        "1. **Synthetic Dataset:** All 1,000 sessions are generated synthetically using probabilistic behavioral distributions; "
        "model weights must be retrained on production clickstream/order logs before live deployment.\n"
        "2. **Leakage Prevention & Post-Purchase Isolation:** Post-outcome and post-purchase fields (`abandoned`, `converted`, `stage_reached`, `order_delay_days`, `refund_pending_days`, `return_attempts`, `damage_reported`, `cancellation_requested`) "
        "are strictly excluded from Random Forest features, and evaluation uses a stratified 75/25 hold-out split.\n"
        "3. **Simulated Recovery & Counterfactual What-If:** Ticket dispatches, `Recovered (Simulated)` outcomes, and What-If risk reductions are simulated model predictions, not proven causal effects.\n"
        "4. **Policy Guardrails:** Recommendations are restricted to operational actions and never promise unauthorized refunds, delivery guarantees, or discounts."
    )

    st.subheader("Regenerate Synthetic Data & Retrain")
    seed_val = st.number_input("Synthetic Seed", min_value=1, max_value=9999, value=42)
    if st.button("Regenerate 1,000 Sessions, Retrain Random Forest & Refresh Tickets"):
        on_reseed_callback(int(seed_val))
        st.success("Regenerated 1,000 synthetic sessions, retrained Random Forest, and refreshed SQLite tickets!")
        st.rerun()
