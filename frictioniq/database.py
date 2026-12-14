from contextlib import contextmanager
from datetime import datetime, timezone
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Generator, List
import pandas as pd

from frictioniq.config import CURRENCY_CODE, DB_PATH, USD_TO_INR_RATE, format_inr


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


POST_PURCHASE_COLUMNS = {
    "post_purchase_issue_type": "TEXT DEFAULT 'None'",
    "order_delay_days": "INTEGER DEFAULT 0",
    "refund_pending_days": "INTEGER DEFAULT 0",
    "return_attempts": "INTEGER DEFAULT 0",
    "damage_reported": "INTEGER DEFAULT 0",
    "cancellation_requested": "INTEGER DEFAULT 0",
    "post_purchase_frictions_json": "TEXT DEFAULT '[]'",
    "post_purchase_department": "TEXT DEFAULT ''",
    "currency_code": "TEXT DEFAULT 'USD'",
}


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                started_at TEXT NOT NULL,
                device_type TEXT NOT NULL,
                customer_segment TEXT NOT NULL,
                scenario_label TEXT NOT NULL,
                stage_reached TEXT NOT NULL,
                cart_value REAL NOT NULL,
                abandoned INTEGER NOT NULL,
                converted INTEGER NOT NULL,
                payment_failure_count INTEGER NOT NULL,
                payment_retry_count INTEGER NOT NULL,
                delivery_checks INTEGER NOT NULL,
                estimated_delivery_days INTEGER NOT NULL,
                shipping_fee REAL NOT NULL,
                unexpected_fee_amount REAL NOT NULL,
                product_clarity_score REAL NOT NULL,
                spec_faq_clicks INTEGER NOT NULL,
                comparison_count INTEGER NOT NULL,
                recommendation_relevance_score REAL NOT NULL,
                recommendation_clicks INTEGER NOT NULL,
                coupon_attempts INTEGER NOT NULL,
                coupon_failed_count INTEGER NOT NULL,
                page_load_ms REAL NOT NULL,
                checkout_duration_sec REAL NOT NULL,
                session_duration_sec REAL NOT NULL,
                is_mobile INTEGER NOT NULL,
                is_new_customer INTEGER NOT NULL,
                feedback_text TEXT,
                feedback_sentiment_score REAL NOT NULL,
                events_json TEXT NOT NULL,
                predicted_risk_prob REAL DEFAULT 0.0,
                risk_tier TEXT DEFAULT 'Low',
                revenue_exposure REAL DEFAULT 0.0,
                detected_frictions_json TEXT DEFAULT '[]',
                primary_root_cause TEXT DEFAULT '',
                assigned_department TEXT DEFAULT '',
                is_synthetic INTEGER DEFAULT 1
            )
            """
        )
        # Preserve existing records while safely adding post-purchase columns if absent
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        for col_name, col_def in POST_PURCHASE_COLUMNS.items():
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE sessions ADD COLUMN {col_name} {col_def}")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recovery_tickets (
                ticket_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                priority TEXT NOT NULL,
                assigned_department TEXT NOT NULL,
                primary_root_cause TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                customer_message TEXT NOT NULL,
                message_source TEXT NOT NULL,
                revenue_exposure REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                notes TEXT DEFAULT '',
                is_simulated INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                currency_code TEXT DEFAULT 'INR'
            )
            """
        )
        ticket_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(recovery_tickets)").fetchall()
        }
        if "currency_code" not in ticket_cols:
            conn.execute("ALTER TABLE recovery_tickets ADD COLUMN currency_code TEXT DEFAULT 'USD'")
        conn.commit()


def _convert_dollar_strings(text: str, rate: float) -> str:
    if not text or "$" not in text:
        return text
    def _repl(match: re.Match) -> str:
        num = float(match.group(1).replace(",", ""))
        return format_inr(round(num * rate, 2))
    return re.sub(r"\$([0-9,]+(?:\.[0-9]+)?)", _repl, text)


def migrate_usd_records_to_inr(rate: float = USD_TO_INR_RATE, db_path: Path = DB_PATH) -> Dict[str, int]:
    """
    Explicitly convert any existing USD SQLite records to INR once using the documented
    exchange rate, guarded by `currency_code` so repeat calls never double-convert.
    """
    init_db(db_path)
    migrated_sessions = 0
    migrated_tickets = 0
    with get_connection(db_path) as conn:
        usd_sessions = conn.execute(
            "SELECT session_id, cart_value, shipping_fee, unexpected_fee_amount, revenue_exposure, events_json "
            "FROM sessions WHERE COALESCE(currency_code, 'USD') != ?",
            (CURRENCY_CODE,),
        ).fetchall()
        for row in usd_sessions:
            conn.execute(
                """
                UPDATE sessions
                SET cart_value = ?,
                    shipping_fee = ?,
                    unexpected_fee_amount = ?,
                    revenue_exposure = ?,
                    events_json = ?,
                    currency_code = ?
                WHERE session_id = ?
                """,
                (
                    round(float(row["cart_value"]) * rate, 2),
                    round(float(row["shipping_fee"]) * rate, 2),
                    round(float(row["unexpected_fee_amount"]) * rate, 2),
                    round(float(row["revenue_exposure"]) * rate, 2),
                    _convert_dollar_strings(str(row["events_json"]), rate),
                    CURRENCY_CODE,
                    row["session_id"],
                ),
            )
            migrated_sessions += 1

        usd_tickets = conn.execute(
            "SELECT ticket_id, revenue_exposure, customer_message "
            "FROM recovery_tickets WHERE COALESCE(currency_code, 'USD') != ?",
            (CURRENCY_CODE,),
        ).fetchall()
        for t in usd_tickets:
            conn.execute(
                """
                UPDATE recovery_tickets
                SET revenue_exposure = ?,
                    customer_message = ?,
                    currency_code = ?
                WHERE ticket_id = ?
                """,
                (
                    round(float(t["revenue_exposure"]) * rate, 2),
                    _convert_dollar_strings(str(t["customer_message"]), rate),
                    CURRENCY_CODE,
                    t["ticket_id"],
                ),
            )
            migrated_tickets += 1
        conn.commit()
    return {"migrated_sessions": migrated_sessions, "migrated_tickets": migrated_tickets}


def save_sessions_df(df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM sessions")
        df.to_sql("sessions", conn, if_exists="append", index=False)
        conn.commit()


def load_sessions_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM sessions", conn)


def update_session_predictions(df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    rows = [
        (
            float(r["predicted_risk_prob"]),
            str(r["risk_tier"]),
            float(r["revenue_exposure"]),
            str(r["detected_frictions_json"]),
            str(r["primary_root_cause"]),
            str(r["assigned_department"]),
            str(r.get("post_purchase_frictions_json", "[]")),
            str(r.get("post_purchase_department", "")),
            str(r.get("post_purchase_issue_type", "None")),
            int(r.get("order_delay_days", 0)),
            int(r.get("refund_pending_days", 0)),
            int(r.get("return_attempts", 0)),
            int(r.get("damage_reported", 0)),
            int(r.get("cancellation_requested", 0)),
            str(r["session_id"]),
        )
        for _, r in df.iterrows()
    ]
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            UPDATE sessions
            SET predicted_risk_prob = ?,
                risk_tier = ?,
                revenue_exposure = ?,
                detected_frictions_json = ?,
                primary_root_cause = ?,
                assigned_department = ?,
                post_purchase_frictions_json = ?,
                post_purchase_department = ?,
                post_purchase_issue_type = ?,
                order_delay_days = ?,
                refund_pending_days = ?,
                return_attempts = ?,
                damage_reported = ?,
                cancellation_requested = ?
            WHERE session_id = ?
            """,
            rows,
        )
        conn.commit()


def upsert_recovery_tickets(tickets: List[Dict[str, Any]], replace: bool = False, db_path: Path = DB_PATH) -> int:
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        if replace:
            conn.execute("DELETE FROM recovery_tickets")
        inserted = 0
        for t in tickets:
            existing = conn.execute(
                "SELECT ticket_id FROM recovery_tickets WHERE ticket_id = ?",
                (t["ticket_id"],),
            ).fetchone()
            if existing:
                continue
            conn.execute(
                """
                INSERT INTO recovery_tickets (
                    ticket_id, session_id, customer_id, priority, assigned_department,
                    primary_root_cause, recommended_action, customer_message, message_source,
                    revenue_exposure, status, notes, is_simulated, created_at, updated_at, currency_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    t["ticket_id"],
                    t["session_id"],
                    t["customer_id"],
                    t["priority"],
                    t["assigned_department"],
                    t["primary_root_cause"],
                    t["recommended_action"],
                    t["customer_message"],
                    t["message_source"],
                    float(t["revenue_exposure"]),
                    t.get("status", "Open"),
                    t.get("notes", ""),
                    int(t.get("is_simulated", 1)),
                    t.get("created_at", now),
                    now,
                    t.get("currency_code", CURRENCY_CODE),
                ),
            )
            inserted += 1
        conn.commit()
    return inserted


def load_tickets_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM recovery_tickets ORDER BY revenue_exposure DESC, created_at DESC",
            conn,
        )


def update_ticket_status(ticket_id: str, status: str, notes: str = "", db_path: Path = DB_PATH) -> bool:
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE recovery_tickets
            SET status = ?, notes = ?, updated_at = ?
            WHERE ticket_id = ?
            """,
            (status, notes, now, ticket_id),
        )
        conn.commit()
        return cur.rowcount > 0


def compute_recovery_impact_analytics(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Dynamically compute recovery rate, resolution rate, simulated recovered revenue,
    and revenue exposure from SQLite while preventing duplicate revenue counting for
    multiple tickets belonging to the same session.
    """
    sessions_df = load_sessions_df(db_path)
    tickets_df = load_tickets_df(db_path)

    total_exposure_all_sessions = float(sessions_df["revenue_exposure"].sum()) if not sessions_df.empty else 0.0
    if tickets_df.empty:
        return {
            "total_tickets": 0,
            "unique_ticketed_sessions": 0,
            "resolved_tickets": 0,
            "recovered_tickets": 0,
            "resolution_rate_pct": 0.0,
            "recovery_rate_pct": 0.0,
            "ticketed_revenue_exposure": 0.0,
            "simulated_recovered_revenue": 0.0,
            "remaining_ticketed_exposure": 0.0,
            "total_platform_exposure": round(total_exposure_all_sessions, 2),
        }

    resolved_statuses = {"Action Sent (Simulated)", "Recovered (Simulated)", "Dismissed"}
    total_tickets = len(tickets_df)
    resolved_tickets = int(tickets_df["status"].isin(resolved_statuses).sum())
    recovered_tickets = int((tickets_df["status"] == "Recovered (Simulated)").sum())
    resolution_rate = round((resolved_tickets / total_tickets) * 100.0, 2) if total_tickets else 0.0

    # Deduplicate by session_id so multiple tickets on the same session never double-count revenue
    sess_group = tickets_df.groupby("session_id", as_index=False).agg(
        session_exposure=("revenue_exposure", "max"),
        is_recovered=("status", lambda s: bool((s == "Recovered (Simulated)").any())),
        is_resolved=("status", lambda s: bool(s.isin(resolved_statuses).all())),
    )
    unique_sessions = len(sess_group)
    recovered_sessions = int(sess_group["is_recovered"].sum())
    recovery_rate = round((recovered_sessions / unique_sessions) * 100.0, 2) if unique_sessions else 0.0

    ticketed_exposure = round(float(sess_group["session_exposure"].sum()), 2)
    sim_recovered_rev = round(float(sess_group.loc[sess_group["is_recovered"], "session_exposure"].sum()), 2)
    remaining_exposure = round(float(sess_group.loc[~sess_group["is_recovered"], "session_exposure"].sum()), 2)

    return {
        "total_tickets": total_tickets,
        "unique_ticketed_sessions": unique_sessions,
        "resolved_tickets": resolved_tickets,
        "recovered_tickets": recovered_tickets,
        "resolution_rate_pct": resolution_rate,
        "recovery_rate_pct": recovery_rate,
        "ticketed_revenue_exposure": ticketed_exposure,
        "simulated_recovered_revenue": sim_recovered_rev,
        "remaining_ticketed_exposure": remaining_exposure,
        "total_platform_exposure": round(total_exposure_all_sessions, 2),
    }


def compute_department_intelligence(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Aggregate department-wise total, pending, resolved tickets, resolution rates, and top causes."""
    from frictioniq.config import DEPARTMENTS

    tickets_df = load_tickets_df(db_path)
    pending_statuses = {"Open", "In Progress"}
    resolved_statuses = {"Action Sent (Simulated)", "Recovered (Simulated)", "Dismissed"}

    rows = []
    for dept in DEPARTMENTS:
        sub = tickets_df[tickets_df["assigned_department"] == dept] if not tickets_df.empty else pd.DataFrame()
        total = len(sub)
        pending = int(sub["status"].isin(pending_statuses).sum()) if total else 0
        resolved = int(sub["status"].isin(resolved_statuses).sum()) if total else 0
        res_rate = round((resolved / total) * 100.0, 1) if total else 0.0
        # Deduplicate session exposure within department view
        exposure = round(float(sub.groupby("session_id")["revenue_exposure"].max().sum()), 2) if total else 0.0
        top_causes = (
            ", ".join(sub["primary_root_cause"].value_counts().head(2).index.tolist())
            if total
            else "None"
        )
        rows.append(
            {
                "Department": dept,
                "Total Tickets": total,
                "Pending Tickets": pending,
                "Resolved Tickets": resolved,
                "Resolution Rate (%)": res_rate,
                "Unique Session Exposure (₹)": exposure,
                "Recurring Friction Categories": top_causes,
            }
        )
    return pd.DataFrame(rows)
