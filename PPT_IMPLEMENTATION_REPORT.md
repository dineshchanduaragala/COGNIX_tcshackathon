# FrictionIQ – Technical Implementation Report (TCS Hackathon)

> **Verification & Scope Notice:** All metrics, database schemas, model parameters, test results, and code descriptions in this document are extracted directly from the FrictionIQ codebase, `data/frictioniq.db`, `data/rf_abandonment_model.joblib`, and executed `pytest` / `pip check` / `AppTest` runs. Synthetic datasets, counterfactual What-If scores, and SQLite recovery ticket outcomes are simulated for prototype demonstration and are explicitly labeled as such.

---

## 1. Project Overview

- **Project Name:** FrictionIQ – AI-Powered Customer Journey Intelligence and Recovery Platform
- **Objective:** Detect pre-purchase and post-purchase customer journey friction in e-commerce, predict cart/checkout abandonment risk using leakage-free machine learning, explain likely root causes with concrete behavioral evidence, generate policy-safe cause-specific recovery recommendations, and route recovery tickets automatically to responsible business departments.
- **Problem Statement Alignment:** E-commerce teams often observe aggregate abandonment or support volume without knowing *where* friction compounds, *why* a customer dropped off, *how much revenue* is exposed, or *which department* should intervene. FrictionIQ unifies journey telemetry, ML risk scoring, multi-signal friction DNA, counterfactual recovery simulation, and departmental ticket routing in a lightweight single-command platform (`streamlit run app.py`).

### Complete Implemented Feature List
1. **Synthetic E-Commerce Telemetry Generator (INR `₹`):** Generates 1,000 realistic sessions across 7 behavioral scenarios and 5 post-purchase issue categories with SHA-256 anonymized customer identifiers (`CUST-ANON-*`).
2. **Leakage-Free Abandonment Risk Prediction:** Stratified 75/25 `RandomForestClassifier` trained strictly on pre-abandonment signals, predicting abandonment probability, risk tier (`Low` / `Medium` / `High`), and **Revenue Exposure** (`cart_value × predicted_risk_prob`) in `₹`.
3. **Pre-Purchase Multi-Signal Friction Detection & Friction DNA:** Evaluates 6 pre-purchase friction types, ranks primary and secondary friction, computes severity scores (`0.0–1.0`), extracts supporting evidence, and renders a Plotly **Friction DNA** profile.
4. **Isolated Post-Purchase Friction Detection:** Separately detects `Delayed Order`, `Pending Refund`, `Return Difficulty`, `Damaged Product`, and `Cancellation Concern` on completed orders (`converted == 1`) without leaking into the abandonment model.
5. **Interactive Live Friction & Recovery What-If Simulator:** Real-time adjustment of cart value (`₹500–₹80,000`), payment failures, delivery checks, unexpected charges, product clarity, recommendation relevance, and feedback sentiment, paired with counterfactual resolution toggles to recalculate simulated risk and exposure reduction.
6. **Cause-Specific Policy-Safe Recovery Engine & Gemini AI Integration:** Generates actionable operational recommendations (never promising unauthorized refunds, delivery guarantees, or discounts) and personalized assistance messages via `gemini-3.5-flash-lite` (`google-genai`) with automatic deterministic template fallback.
7. **SQLite Recovery Center, Department Intelligence & Deduplicated Impact Analytics:** Persists tickets in `data/frictioniq.db`, computes department-wise pending/resolved workloads and resolution rates across 5 departments, and deduplicates revenue impact by `session_id`.

### Target Users & Business Departments
- **Target Users:** E-Commerce Product Managers, Growth/Conversion Analysts, Operations Leads, Support Managers, and Executive Stakeholders.
- **Responsible Business Departments:** `Payment Operations`, `Logistics`, `Product`, `Marketing`, and `Customer Support`.

---

## 2. Architecture

- **Architecture Type:** Lightweight **Modular Monolithic** Python application (Streamlit UI + in-process domain modules + local SQLite database; no separate backend server or microservices).

### Folder Structure & Module Responsibilities

```text
d:\tcshackathon\
├── app.py                         # Streamlit entry point, cached bootstrap, sidebar navigation & error handling
├── requirements.txt               # Core pinned dependencies
├── README.md                      # Architecture, setup, demo walkthrough & model limitations
├── .env / .env.example            # Environment variables (GEMINI_API_KEY, GEMINI_MODEL, SQLite/model paths)
├── .gitignore                     # Excludes .env, .venv, *.db, *.joblib, caches
├── data/
│   ├── frictioniq.db              # SQLite database (sessions + recovery_tickets)
│   └── rf_abandonment_model.joblib# Persisted RandomForestClassifier + metrics + feature importances
├── frictioniq/
│   ├── __init__.py                # Package marker
│   ├── config.py                  # Env vars, INR constants (₹/INR, USD_TO_INR_RATE=83.5), format_inr(), departments
│   ├── data_generator.py          # 1,000 synthetic Indian e-commerce sessions, SHA-256 anonymization, event timelines
│   ├── database.py                # SQLite schema/migration, one-time USD->INR migration, Department Intelligence & Impact Analytics
│   ├── friction_detector.py       # Pre-purchase multi-signal detector (Friction DNA) & isolated post-purchase detector
│   ├── ml_predictor.py            # Leakage-safe Random Forest training/evaluation, batch & single-session prediction
│   ├── recovery_engine.py         # Policy-safe cause-specific recommendations, Gemini API client + deterministic fallback
│   └── ui_pages.py                # 5 modular Streamlit pages (Dashboard, Journey Analysis, Live Simulator, Recovery Center, ML & Limitations)
└── tests/
    └── test_frictioniq.py         # 8 automated Pytest unit & integration tests
```

### System Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit UI (app.py + ui_pages.py)"] -->|"Bootstrap / Retrain"| ML["ML Predictor (ml_predictor.py)"]
    UI -->|"Inspect / Simulate"| FD["Friction Detector (friction_detector.py)"]
    UI -->|"Draft Message / Ticket"| RE["Recovery Engine (recovery_engine.py)"]
    UI -->|"Read / Update Tickets"| DB["SQLite Store (database.py -> data/frictioniq.db)"]
    DG["Synthetic Generator (data_generator.py)"] -->|"1,000 Anonymized Sessions"| DB
    DB -->|"Pre-Abandonment Features"| ML
    ML -->|"Risk Prob & Exposure"| DB
    FD -->|"Pre-Purchase DNA & Post-Purchase Issues"| DB
    RE -->|"Optional API Call (12s timeout)"| GEM["Gemini API (gemini-3.5-flash-lite)"]
    RE -->|"Fallback on No Key / Error"| TPL["Deterministic Policy-Safe Templates"]
```

### Data & Recovery Flow

```mermaid
flowchart LR
    A["Synthetic Data Generation (INR)"] --> B["SQLite Persistence + SHA-256 Anonymization"]
    B --> C["Stratified 75/25 Random Forest Training"]
    C --> D["Abandonment Risk & Revenue Exposure"]
    B --> E["Multi-Signal Friction DNA & Post-Purchase Rules"]
    D --> F["Department Routing & Policy-Safe Actions"]
    E --> F
    F --> G["Gemini AI / Template Message"]
    G --> H["Recovery Center & Deduplicated Impact Analytics"]
```

---

## 3. Dataset

### Source, Methodology & Volume
- **Source:** 100% synthetic dataset generated deterministically in [data_generator.py](file:///d:/tcshackathon/frictioniq/data_generator.py) using `numpy.random.default_rng(seed=42)`.
- **Total Records:** **1,000 sessions** across **333 unique anonymized customers** (drawn from a 360-customer synthetic pool).
- **Currency & Pricing Methodology:** Existing SQLite records were explicitly migrated once from USD to INR using `USD_TO_INR_RATE = 83.5` in `migrate_usd_records_to_inr()`. New synthetic runs generate Indian e-commerce cart values natively (`₹499–₹75,000`). In the current SQLite database (`data/frictioniq.db`), cart values span **₹2,087.50 to ₹45,485.79** with an average cart value of **₹12,045.60**.

### Exact `sessions` Schema (47 Columns)

| Column | SQLite Type | Default | Description |
|---|---|---|---|
| `session_id` | `TEXT` (PK) | — | Unique session ID (`SESS-00001`..`SESS-01000`) |
| `customer_id` | `TEXT` | — | SHA-256 anonymized ID (`CUST-ANON-<10 hex>`) |
| `started_at` | `TEXT` | — | UTC ISO-8601 session start timestamp |
| `device_type` | `TEXT` | — | `mobile`, `desktop`, or `tablet` |
| `customer_segment` | `TEXT` | — | `New`, `Returning`, `VIP`, or `Price-Sensitive` |
| `scenario_label` | `TEXT` | — | Ground-truth synthetic scenario category |
| `stage_reached` | `TEXT` | — | Furthest stage (`Discovery`..`Completed`) |
| `cart_value` | `REAL` | — | Numeric cart/order value in INR |
| `abandoned` | `INTEGER` | — | Binary target (`1` = abandoned, `0` = converted) |
| `converted` | `INTEGER` | — | Inverse binary flag (`1 - abandoned`) |
| `payment_failure_count` | `INTEGER` | — | Failed payment attempts in session |
| `payment_retry_count` | `INTEGER` | — | Payment retry attempts |
| `delivery_checks` | `INTEGER` | — | Delivery estimator lookup count |
| `estimated_delivery_days` | `INTEGER` | — | Displayed transit days estimate |
| `shipping_fee` | `REAL` | — | Shipping fee in INR |
| `unexpected_fee_amount` | `REAL` | — | Late checkout surcharge in INR |
| `product_clarity_score` | `REAL` | — | Product info clarity score (`0.25–0.96`) |
| `spec_faq_clicks` | `INTEGER` | — | Spec/FAQ interaction count |
| `comparison_count` | `INTEGER` | — | Product comparison actions |
| `recommendation_relevance_score` | `REAL` | — | Relevance score (`0.10–0.95`) |
| `recommendation_clicks` | `INTEGER` | — | Clicked recommendations |
| `coupon_attempts` | `INTEGER` | — | Promo code entry count |
| `coupon_failed_count` | `INTEGER` | — | Rejected promo attempts |
| `page_load_ms` | `REAL` | — | Average page load latency (ms) |
| `checkout_duration_sec` | `REAL` | — | Time spent in checkout (seconds) |
| `session_duration_sec` | `REAL` | — | Total session duration (seconds) |
| `is_mobile` | `INTEGER` | — | `1` if mobile device else `0` |
| `is_new_customer` | `INTEGER` | — | `1` if `New` segment else `0` |
| `feedback_text` | `TEXT` | — | Simulated shopper feedback text |
| `feedback_sentiment_score` | `REAL` | — | Sentiment polarity (`-0.90` to `+0.75`) |
| `events_json` | `TEXT` | — | Chronological JSON list of session events |
| `predicted_risk_prob` | `REAL` | `0.0` | Random Forest abandonment probability |
| `risk_tier` | `TEXT` | `'Low'` | `Low`, `Medium`, or `High` |
| `revenue_exposure` | `REAL` | `0.0` | `cart_value × predicted_risk_prob` (INR) |
| `detected_frictions_json` | `TEXT` | `'[]'` | JSON array of multi-signal frictions |
| `primary_root_cause` | `TEXT` | `''` | Mapped primary business root cause |
| `assigned_department` | `TEXT` | `''` | Auto-assigned responsible department |
| `is_synthetic` | `INTEGER` | `1` | Synthetic data indicator (`1`) |
| `post_purchase_issue_type` | `TEXT` | `'None'` | Post-purchase issue on completed orders |
| `order_delay_days` | `INTEGER` | `0` | Days delayed beyond estimate |
| `refund_pending_days` | `INTEGER` | `0` | Days refund settlement pending |
| `return_attempts` | `INTEGER` | `0` | Failed self-service return portal attempts |
| `damage_reported` | `INTEGER` | `0` | Transit damage reported (`0`/`1`) |
| `cancellation_requested` | `INTEGER` | `0` | Post-order cancellation request (`0`/`1`) |
| `post_purchase_frictions_json` | `TEXT` | `'[]'` | JSON array of post-purchase frictions |
| `post_purchase_department` | `TEXT` | `''` | Department routed for post-purchase issue |
| `currency_code` | `TEXT` | `'USD'` | `'INR'` after migration / native generation |

### Five Representative Anonymized Sample Records (from `data/frictioniq.db`)

| Session ID | Anonymized Customer ID | Segment / Device | Scenario | Stage | Cart Value (₹) | Abandoned | Risk Prob (Tier) | Exposure (₹) | Department |
|---|---|---|---|---|---:|---:|---|---:|---|
| `SESS-00002` | `CUST-ANON-3C8672866B` | Price-Sensitive / tablet | `successful_purchase` | Completed | ₹8,360.02 | 0 | 8.76% (`Low`) | ₹732.34 | Marketing |
| `SESS-00001` | `CUST-ANON-667315AE3C` | VIP / desktop | `payment_failure` | Payment | ₹4,957.39 | 1 | 83.06% (`High`) | ₹4,117.61 | Payment Operations |
| `SESS-00004` | `CUST-ANON-28A986C295` | VIP / desktop | `delivery_uncertainty` | Completed | ₹15,003.28 | 0 | 82.86% (`High`) | ₹12,431.72 | Logistics |
| `SESS-00006` | `CUST-ANON-B25CDDEAFE` | Price-Sensitive / mobile | `unclear_product_info` | Cart | ₹15,222.05 | 1 | 75.39% (`High`) | ₹11,475.90 | Product |
| `SESS-00003` | `CUST-ANON-441C2E0F00` | Returning / desktop | `unexpected_charges` | Checkout | ₹11,528.01 | 1 | 82.36% (`High`) | ₹9,494.47 | Marketing |

### Outcome, Scenario & Post-Purchase Distributions
- **Converted vs. Abandoned:** `535` converted (**53.50%**) vs. `465` abandoned (**46.50%**).
- **Journey Funnel Reach:** Discovery: `1,000` → Product View: `985` → Cart: `921` → Checkout: `841` → Payment: `633` → Completed: `535`.
- **Scenario Distribution:** `successful_purchase`: `425`, `payment_failure`: `125`, `delivery_uncertainty`: `124`, `unexpected_charges`: `102`, `unclear_product_info`: `90`, `poor_recommendations`: `84`, `negative_feedback`: `50`.
- **Post-Purchase Issue Distribution (Completed Orders Only):** `None`: `942`, `Delayed Order`: `20`, `Return Difficulty`: `14`, `Pending Refund`: `10`, `Cancellation Concern`: `8`, `Damaged Product`: `6` (**58 total post-purchase issues** across `Logistics`: 26, `Customer Support`: 22, `Payment Operations`: 10).

### Preprocessing, Anonymization & Target Leakage Prevention
- **Anonymization:** Raw identifiers are hashed via SHA-256 (`hashlib.sha256(...).hexdigest()[:10].upper()`) into `CUST-ANON-<HASH>` before storage; no PII is stored in SQLite.
- **Target Leakage Prevention:** Post-outcome (`abandoned`, `converted`, `stage_reached`, `session_duration_sec`) and post-purchase (`order_delay_days`, `refund_pending_days`, `return_attempts`, `damage_reported`, `cancellation_requested`, `post_purchase_issue_type`) columns are strictly excluded from `FEATURE_COLUMNS`.

---

## 4. Machine Learning

- **Algorithm & Rationale:** `RandomForestClassifier` (`scikit-learn 1.9.1`). Selected for strong non-linear tabular modeling without requiring feature scaling, robustness to heterogeneous feature scales (latency ms vs. INR values vs. scores), interpretable feature importances, and zero external deep-learning runtime overhead.
- **Target Variable:** `abandoned` (`0` = converted, `1` = abandoned).
- **Exact 19 Input Features (`FEATURE_COLUMNS`):** `cart_value`, `payment_failure_count`, `payment_retry_count`, `delivery_checks`, `estimated_delivery_days`, `shipping_fee`, `unexpected_fee_amount`, `product_clarity_score`, `spec_faq_clicks`, `comparison_count`, `recommendation_relevance_score`, `recommendation_clicks`, `coupon_attempts`, `coupon_failed_count`, `page_load_ms`, `checkout_duration_sec`, `is_mobile`, `is_new_customer`, `feedback_sentiment_score`.
- **Hyperparameters & Training Methodology:** `n_estimators=200`, `max_depth=8`, `min_samples_leaf=5`, `class_weight="balanced"`, `criterion="gini"`, `max_features="sqrt"`, `bootstrap=True`, `random_state=42`, `n_jobs=-1`.
- **Train-Test Split:** Stratified 75/25 hold-out split (`train_rows = 750`, `test_rows = 250`, `random_state=42`).

### Held-Out Test Set Evaluation Metrics
| Metric | Verified Score |
|---|---:|
| **Accuracy** | **0.7920 (79.2%)** |
| **Precision** | **0.7192** |
| **Recall** | **0.9052** |
| **F1-Score** | **0.8015** |
| **ROC-AUC** | **0.7871** |

- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[93, 41], [11, 105]]` (`93` true conversions, `41` false positives, `11` false negatives, `105` true abandonments).

### Feature Importances (Persisted Model `rf_abandonment_model.joblib`)
| Rank | Feature | Importance | Rank | Feature | Importance |
|---:|---|---:|---:|---|---:|
| 1 | `feedback_sentiment_score` | 0.3895 | 11 | `comparison_count` | 0.0286 |
| 2 | `page_load_ms` | 0.1068 | 12 | `payment_retry_count` | 0.0209 |
| 3 | `shipping_fee` | 0.0984 | 13 | `payment_failure_count` | 0.0199 |
| 4 | `checkout_duration_sec` | 0.0589 | 14 | `recommendation_clicks` | 0.0198 |
| 5 | `product_clarity_score` | 0.0451 | 15 | `spec_faq_clicks` | 0.0172 |
| 6 | `recommendation_relevance_score` | 0.0414 | 16 | `coupon_attempts` | 0.0099 |
| 7 | `cart_value` | 0.0360 | 17 | `coupon_failed_count` | 0.0047 |
| 8 | `estimated_delivery_days` | 0.0327 | 18 | `is_new_customer` | 0.0047 |
| 9 | `delivery_checks` | 0.0306 | 19 | `is_mobile` | 0.0046 |
| 10 | `unexpected_fee_amount` | 0.0302 | | | |

- **Model Limitations:** Trained on 1,000 synthetic sessions rather than production clickstream logs; `feedback_sentiment_score` carries high weight (`0.3895`) in synthetic data and assumes pre-exit feedback signals are available; risk tiers (`>= 0.65` High, `>= 0.35` Medium, `< 0.35` Low) use fixed heuristic cutoffs.

---

## 5. Friction Detection

### Pre-Purchase Multi-Signal Categories & Rules ([friction_detector.py](file:///d:/tcshackathon/frictioniq/friction_detector.py))

| Category | Multi-Signal Trigger Rule | Severity Score Formula | Severity Label | Stage |
|---|---|---|---|---|
| `Payment Failure` | `payment_failure_count >= 1` OR (`payment_retry_count >= 2` and `page_load_ms >= 1200`) | `min(0.98, 0.65 + 0.12*fails + 0.05*retries)` | `Critical` if `fails >= 2` else `High` | `Payment` |
| `Delivery Uncertainty` | `delivery_checks >= 3` OR (`delivery_checks >= 2` and `estimated_delivery_days >= 6`) | `min(0.92, 0.52 + 0.08*checks + 0.02*days)` | `High` if `days >= 7` or `checks >= 4` else `Medium` | `Checkout` |
| `Unclear Product Information` | `product_clarity_score < 0.62` OR (`spec_faq_clicks >= 3` and `comparison_count >= 3`) | `min(0.90, 0.50 + (0.70 - min(0.70, clarity))*0.6 + 0.04*spec_clicks)` | `High` if `clarity < 0.45` else `Medium` | `Product View` |
| `Unexpected Charges` | `unexpected_fee_amount >= 150.0` OR (`coupon_failed_count >= 1` and `shipping_fee >= 99.0`) OR `coupon_failed_count >= 2` | `min(0.94, 0.55 + fee/3000 + 0.10*coupon_failed)` | `Critical` if `fee >= 600` else `High` | `Checkout` |
| `Poor Recommendations` | `recommendation_relevance_score < 0.45` OR (`recommendation_clicks >= 3` and `rec_rel < 0.55`) | `min(0.85, 0.48 + (0.60 - rec_rel)*0.7)` | `Medium` | `Product View` |
| `Negative Feedback` | `feedback_sentiment_score <= -0.30` OR (`sent <= -0.15` and `len(feedback_text) > 10`) | `min(0.93, 0.55 + abs(sent)*0.35)` | `High` if `sent <= -0.50` else `Medium` | Dynamic (`stage_reached`) |

- **Fallback Categories:** If no rule fires and `predicted_risk_prob >= 0.45`, classified as `General Checkout Hesitation` (`Medium`); otherwise `No Major Friction` (`Low`).

### Post-Purchase Friction Categories (Isolated Detector)
Applies strictly when `converted == 1`:
- `Delayed Order` (`order_delay_days >= 2` → `Logistics`)
- `Pending Refund` (`refund_pending_days >= 3` → `Payment Operations`)
- `Return Difficulty` (`return_attempts >= 2` → `Customer Support`)
- `Damaged Product` (`damage_reported >= 1` → `Logistics`)
- `Cancellation Concern` (`cancellation_requested >= 1` → `Customer Support`)

### Primary/Secondary Identification & Friction DNA Methodology
Each session's triggered friction objects are sorted descending by `score`: index `0` becomes `primary_friction` and index `1` (when present) becomes `secondary_friction`. Across the 1,000 sessions in SQLite, **377 sessions** exhibit **multi-friction DNA** (`>= 2` simultaneous friction signals), visualized via a Plotly horizontal severity-score bar chart in Customer Journey Analysis.

---

## 6. Recovery Engine

- **Cause-Specific Recommendation Logic & Guardrails ([recovery_engine.py](file:///d:/tcshackathon/frictioniq/recovery_engine.py)):** Maps each friction category to an operational remedy (e.g., 1-click UPI/Wallet/NetBanking retry for `Payment Failure`; itemized GST/shipping breakdown for `Unexpected Charges`; spec sheet + specialist Q&A for `Unclear Product Information`). Both templates and Gemini prompts enforce strict guardrails prohibiting unauthorized refunds, delivery guarantees, or discounts.
- **Department Routing:**
  - `Payment Failure`, `Pending Refund` → **Payment Operations**
  - `Delivery Uncertainty`, `Delayed Order`, `Damaged Product` → **Logistics**
  - `Unclear Product Information` → **Product**
  - `Unexpected Charges`, `Poor Recommendations`, `General Checkout Hesitation` → **Marketing**
  - `Negative Feedback`, `Return Difficulty`, `Cancellation Concern` → **Customer Support**
- **Revenue Exposure Formula:** $\text{Revenue Exposure} = \text{Cart Value} \times \text{Predicted Abandonment Probability}$ (for simulated post-purchase tickets, `round(cart_value * 0.35, 2)`).
- **What-If Simulation Methodology & Limitations:** Operators toggle resolution checkboxes (zeroing payment failures/unexpected fees, setting delivery checks to `1` / `3` days, clarity to `0.90`, recommendation relevance to `0.88`, sentiment to `+0.45`) and re-score with the trained Random Forest (`predict_single_session`). Outputs represent **simulated counterfactual predictions, not proven causal uplift**.
- **Gemini Model & Fallback Mechanism:** Uses `google-genai` (`gemini-3.5-flash-lite`) with `HttpOptions(timeout=12000)` (12s). Invalid keys/rate limits (`400`, `401`, `403`, `429`), transient errors (`503`), timeouts, or empty keys fall back silently and deterministically to `Deterministic Template Fallback` without logging secrets.
- **Recovery Ticket Lifecycle:** `Open` → `In Progress` → `Action Sent (Simulated)` / `Recovered (Simulated)` / `Dismissed`.

---

## 7. Database

- **Engine:** Local SQLite (`data/frictioniq.db`) accessed via context-managed connections in [database.py](file:///d:/tcshackathon/frictioniq/database.py).
- **Tables & Keys:**
  - `sessions` (47 columns, PK `session_id`)
  - `recovery_tickets` (16 columns, PK `ticket_id`, logical FK `session_id` referencing `sessions.session_id`)

```mermaid
erDiagram
    SESSIONS ||--o{ RECOVERY_TICKETS : "generates"
    SESSIONS {
        TEXT session_id PK
        TEXT customer_id
        REAL cart_value
        INTEGER abandoned
        INTEGER converted
        REAL predicted_risk_prob
        TEXT risk_tier
        REAL revenue_exposure
        TEXT assigned_department
        TEXT post_purchase_issue_type
        TEXT currency_code
    }
    RECOVERY_TICKETS {
        TEXT ticket_id PK
        TEXT session_id
        TEXT customer_id
        TEXT priority
        TEXT assigned_department
        TEXT primary_root_cause
        TEXT recommended_action
        TEXT customer_message
        TEXT message_source
        REAL revenue_exposure
        TEXT status
        INTEGER is_simulated
        TEXT currency_code
    }
```

- **Currency Migration & Persistence:** `init_db()` safely migrates schema via `PRAGMA table_info` + `ALTER TABLE`. `migrate_usd_records_to_inr(rate=83.5)` converts any non-`INR` rows once and sets `currency_code = 'INR'`, preventing duplicate conversion on subsequent startups.

---

## 8. Business Analytics (Actual Verified SQLite Snapshot)

| Metric | Verified SQLite Value |
|---|---:|
| **Total Sessions** | **1,000** |
| **Converted Sessions (Conversion Rate)** | **535 (53.50%)** |
| **Abandoned Sessions (Abandonment Rate)** | **465 (46.50%)** |
| **Risk Tier Distribution** | **High: 468**, **Medium: 108**, **Low: 424** |
| **Total Estimated Platform Revenue Exposure (INR)** | **₹57,82,795.69** |
| **Total Recovery Tickets (Unique Sessions)** | **155 (155 unique sessions)** |
| **Pre-Purchase vs. Post-Purchase Tickets** | **120 pre-purchase + 35 post-purchase** |
| **Ticket Status Breakdown** | **Open: 155** (`Resolution Rate: 0.0%`, `Simulated Recovered Revenue: ₹0.00`) |
| **Ticket Priority Breakdown** | **High: 75**, **Critical: 74**, **Medium: 6** |
| **Ticketed Revenue Exposure (Deduplicated)** | **₹21,96,120.99** |
| **Post-Purchase Issues on Completed Orders** | **58** (`Delayed Order: 20`, `Return Difficulty: 14`, `Pending Refund: 10`, `Cancellation Concern: 8`, `Damaged Product: 6`) |

### Department Breakdown (from `compute_department_intelligence`)
| Department | Total Tickets | Pending | Resolved | Unique Session Exposure (₹) |
|---|---:|---:|---:|---:|
| `Logistics` | 48 | 48 | 0 | ₹6,55,435.81 |
| `Marketing` | 37 | 37 | 0 | ₹5,93,035.35 |
| `Customer Support` | 29 | 29 | 0 | ₹3,23,786.27 |
| `Payment Operations` | 26 | 26 | 0 | ₹3,45,888.74 |
| `Product` | 15 | 15 | 0 | ₹2,77,974.82 |

---

## 9. Technology Stack (Installed Verified Versions)

| Technology | Version | Purpose & Selection Rationale |
|---|---|---|
| **Python** | `3.11.9` | Core language for data, ML, and UI unification |
| **Streamlit** | `1.68.0` | Rapid modular monolithic web dashboard without separate frontend/backend servers |
| **Pandas** | `2.2.3` | Tabular transformations, aggregations, and CSV exports |
| **NumPy** | `2.2.6` | Vectorized synthetic distributions and numerical scoring |
| **Scikit-learn** | `1.9.1` | `RandomForestClassifier`, stratified splitting, and evaluation metrics |
| **Plotly** | `7.2.0` | Interactive Funnel, Friction DNA, Risk Tier, Department, and Confusion Matrix charts |
| **Joblib** | `1.6.0` | Model artifact serialization (`rf_abandonment_model.joblib`) |
| **SQLite** | Python stdlib (`sqlite3`) | Zero-setup local relational persistence for sessions and tickets |
| **google-genai** | `3.9.0` | Optional Gemini API client (`gemini-3.5-flash-lite`) for personalized recovery messages |
| **python-dotenv** | `1.2.4` | Secure `.env` configuration loading |
| **Pytest** | `9.2.0` | Automated unit, migration, ML, and UI validation |

---

## 10. Testing and Security

- **Dependency Integrity (`pip check`):** `No broken requirements found.`
- **Automated Test Suite (`pytest -v` in [tests/test_frictioniq.py](file:///d:/tcshackathon/tests/test_frictioniq.py)):** **8 passed in 4.18s**:
  1. `test_indian_currency_formatting_and_constants`
  2. `test_synthetic_1000_sessions_indian_market_and_anonymization`
  3. `test_random_forest_features_leakage_free_and_revenue_exposure`
  4. `test_post_purchase_friction_and_policy_safe_inr_recommendations`
  5. `test_one_time_usd_to_inr_migration_prevents_double_conversion`
  6. `test_friction_dna_department_intelligence_and_deduplicated_impact_analytics`
  7. `test_invalid_gemini_key_graceful_fallback`
  8. `test_recovery_what_if_simulator_reduces_risk_and_exposure`
- **UI Page Verification (`AppTest` + Live HTTP):** All 5 Streamlit pages rendered with `0` exceptions, `0` deprecated `use_container_width` warnings, and `HTTP 200` on live startup.
- **Security & Error Handling:** `.env` excluded in `.gitignore`; sidebar key input masked (`type="password"`); Gemini errors (`400`, `401`, `403`, `429`, `503`, timeouts) caught without logging secret keys; SHA-256 customer IDs prevent PII exposure.

---

## 11. Innovation and Future Scope

### Implemented Competitive Differentiators
- **Multi-Friction DNA:** Captures overlapping frictions per session (primary + secondary + evidence) instead of single-label classification.
- **Pre-Purchase vs. Post-Purchase Separation:** Prevents post-purchase order issues from leaking into pre-abandonment ML features while routing both into unified department queues.
- **Session-Deduplicated Recovery Analytics:** Prevents inflated ROI when multiple tickets exist for the same customer session.
- **Policy-Safe Counterfactual Simulator:** Combines Random Forest What-If scoring with guardrails forbidding unauthorized refunds/discounts/guarantees.

### Current Limitations
- Synthetic dataset and simulated ticket outcomes (no real payment gateway, courier webhook, or email/SMS dispatch).
- Counterfactual What-If adjustments show model score sensitivity, not proven causal uplift.
- Single-node SQLite persistence without multi-user authentication.

### Future Production Improvements
- Connect real clickstream/order/payment event streams (Kafka / PostgreSQL) and retrain Random Forest / XGBoost + SHAP on historical conversion outcomes.
- Add randomized A/B holdout groups to measure true causal recovery lift and calibrate uplift models.
- Integrate ticketing & messaging webhooks (Zendesk, Freshdesk, WhatsApp Business, Razorpay/Cashfree status APIs) with RBAC authentication.

---

## 12. Screenshots

Live browser screenshot capture via the Chrome DevTools browser subagent was blocked during report generation because Chrome remote debugging (`DevToolsActivePort`) was not active on this machine. Once Chrome remote debugging is enabled (`chrome://inspect/#remote-debugging`), capture the following 8 screenshots into `presentation_assets/`:

1. `presentation_assets/01_enterprise_dashboard.png` — Enterprise Dashboard (INR KPIs, Funnel, Friction Distribution, Risk Tiers, Post-Purchase Summary)
2. `presentation_assets/02_customer_journey_analysis.png` — Customer Journey Analysis (filtered table, session metrics, event timeline)
3. `presentation_assets/03_friction_dna.png` — Friction DNA Profile (Plotly multi-friction severity bars & supporting evidence)
4. `presentation_assets/04_live_friction_simulator.png` — Live Friction Simulator (INR sliders & real-time prediction output)
5. `presentation_assets/05_recovery_what_if.png` — Recovery What-If Simulator (Before vs. After risk and reduced revenue exposure)
6. `presentation_assets/06_gemini_recovery_message.png` — Gemini-Generated Policy-Safe Recovery Message (`Gemini AI (gemini-3.5-flash-lite)`)
7. `presentation_assets/07_recovery_center.png` — Recovery Center (Deduplicated Impact Analytics, Department Intelligence, Ticket Queue)
8. `presentation_assets/08_ml_model_limitations.png` — ML Model & Limitations (Precision, Recall, F1, ROC-AUC, Feature Importances, Confusion Matrix)
