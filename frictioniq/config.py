import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("FRICTIONIQ_DATA_DIR", str(BASE_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(os.getenv("FRICTIONIQ_DB_PATH", str(DATA_DIR / "frictioniq.db")))
MODEL_PATH = Path(os.getenv("FRICTIONIQ_MODEL_PATH", str(DATA_DIR / "rf_abandonment_model.joblib")))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

CURRENCY_SYMBOL = "₹"
CURRENCY_CODE = "INR"
USD_TO_INR_RATE = 83.5


def format_inr(amount: float, decimals: int = 2) -> str:
    """Format a numeric amount using Indian numbering conventions (e.g. ₹1,00,000.00)."""
    val = float(amount or 0.0)
    sign = "-" if val < 0 else ""
    abs_val = abs(val)
    formatted = f"{abs_val:.{decimals}f}"
    if "." in formatted:
        int_part, frac_part = formatted.split(".")
        frac_str = f".{frac_part}"
    else:
        int_part, frac_str = formatted, ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        pairs = []
        while len(rest) > 2:
            pairs.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            pairs.append(rest)
        grouped = ",".join(reversed(pairs)) + "," + last3

    return f"{sign}{CURRENCY_SYMBOL}{grouped}{frac_str}"

DEPARTMENTS = [
    "Payment Operations",
    "Logistics",
    "Product",
    "Marketing",
    "Customer Support",
]

TICKET_STATUSES = [
    "Open",
    "In Progress",
    "Action Sent (Simulated)",
    "Recovered (Simulated)",
    "Dismissed",
]
