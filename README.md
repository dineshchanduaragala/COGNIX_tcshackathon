# FrictionIQ – AI-Powered Customer Journey Intelligence and Recovery Platform

FrictionIQ is a lightweight, modular monolithic Streamlit + SQLite application that detects e-commerce customer journey friction (pre-purchase and post-purchase), predicts abandonment risk with a leakage-safe Random Forest model, visualizes multi-friction **Friction DNA**, simulates counterfactual risk reduction via a **Recovery What-If Simulator**, routes tickets to business departments, and tracks deduplicated recovery impact in SQLite.

## Architecture (Modular Monolith)

```
app.py                         # Streamlit entry point & cached bootstrap (preserves existing SQLite records)
frictioniq/
├── config.py                  # Environment variables, INR currency formatting (₹) & department/status constants
├── database.py                # SQLite persistence, one-time USD→INR migration, Department Intelligence & deduplicated Impact Analytics
├── data_generator.py          # 1,000 synthetic Indian e-commerce sessions (INR ₹) & SHA-256 anonymized customer IDs
├── friction_detector.py       # Pre-purchase multi-signal friction DNA + isolated post-purchase friction detector
├── ml_predictor.py            # Leakage-free Random Forest (train/test split) & INR revenue exposure
├── recovery_engine.py         # Policy-safe cause-specific actions in INR (₹) + optional Gemini AI / deterministic template fallback
└── ui_pages.py                # Enterprise Dashboard, Journey Analysis (Friction DNA + Post-Purchase), Live + What-If Simulator, Recovery Center & Dept Intelligence, ML & Limitations
```

## Key Features
1. **Enterprise Dashboard (INR ₹)**: Total sessions, abandonment/conversion rates, at-risk customers, Indian-formatted revenue exposure (`₹1,00,000.00`), journey funnel, friction distribution, and isolated post-purchase friction summary.
2. **Customer Journey Analysis & Friction DNA**: Chronological event timelines, Plotly **Friction DNA** chart showing severity scores for primary/secondary/additional frictions, supporting evidence, and a dedicated **Post-Purchase Friction** tab (`Delayed Order`, `Pending Refund`, `Return Difficulty`, `Damaged Product`, `Cancellation Concern`).
3. **Interactive Live & Recovery What-If Simulator**: Adjust live INR signals (`₹500–₹80,000`) and toggle friction-resolution checkboxes to recalculate abandonment probability and reduced INR revenue exposure using the trained Random Forest model.
4. **Department Intelligence & Recovery Center**: SQLite-backed tickets auto-assigned to `Payment Operations`, `Logistics`, `Product`, `Marketing`, or `Customer Support`, with pending/resolved counts, resolution rates, recurring friction categories, and status management.
5. **Recovery Impact Analytics**: Dynamically computes resolution rate, simulated recovery rate, simulated recovered revenue (`₹`), and remaining exposure from SQLite while deduplicating by `session_id` to avoid double-counting.
6. **Optional Gemini Integration & Guardrails**: Uses Gemini when `GEMINI_API_KEY` is provided in `.env` or sidebar, with deterministic template fallback. Recommendations never promise unauthorized refunds, delivery guarantees, or discounts.

## Quick Start & Demo Instructions

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser:
1. Start on **Enterprise Dashboard** to review KPIs, funnel drop-offs, and post-purchase friction counts.
2. Open **Customer Journey Analysis** → inspect **Friction DNA** on a High-risk session, then switch to **Post-Purchase Friction Analysis** to review delayed/damaged/refund orders.
3. Open **Live Friction Simulator** → adjust sliders and toggle **Recovery What-If Simulator** checkboxes to see counterfactual risk and revenue exposure drop.
4. Open **Recovery Center** → check **Recovery Impact Analytics**, **Department Intelligence**, and update a ticket status to `Recovered (Simulated)` to see SQLite metrics update live.
5. Open **ML Model & Limitations** to inspect held-out Precision, Recall, F1, ROC-AUC, feature importances, and confusion matrix.

### Optional Gemini Setup
Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (default model: `gemini-3.5-flash-lite`, or paste a key in the sidebar **Optional Gemini AI Settings**). `.env` is excluded via `.gitignore` so keys are never committed or logged. When the key is omitted, invalid, rate-limited, or times out, FrictionIQ falls back cleanly to deterministic policy-safe templates.

## Running Tests & Dependency Check

```bash
pytest -v
pip check
```

## Model Limitations & Prototype Disclosures
- **Synthetic Data**: All 1,000 sessions are synthetically generated; model weights must be retrained on production telemetry before live use.
- **Target Leakage Prevention & Post-Purchase Isolation**: Post-outcome (`abandoned`, `converted`, `stage_reached`) and post-purchase (`order_delay_days`, `refund_pending_days`, `return_attempts`, `damage_reported`, `cancellation_requested`) fields are excluded from the Random Forest features.
- **Simulated Counterfactuals & Recovery Actions**: Recovery What-If outputs are simulated model predictions, not proven causal effects; ticket updates do not trigger real emails, refunds, or carrier updates.
