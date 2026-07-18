"""Generate a reproducible, realistic telecom customer churn dataset."""
from pathlib import Path
import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "gender", "senior_citizen", "partner", "dependents", "tenure_months",
    "phone_service", "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection", "tech_support", "streaming_tv",
    "streaming_movies", "contract", "paperless_billing", "payment_method",
    "monthly_charges", "total_charges", "num_support_tickets", "churn",
]


def generate_churn_data(n_rows: int = 4500, random_state: int = 42) -> pd.DataFrame:
    """Create a balanced-enough dataset with interpretable drivers of churn."""
    rng = np.random.default_rng(random_state)
    tenure = np.clip(rng.gamma(2.0, 16, n_rows).astype(int), 0, 72)
    senior = rng.binomial(1, 0.16, n_rows)
    partner = rng.choice(["Yes", "No"], n_rows, p=[0.48, 0.52])
    dependents = np.where(partner == "Yes", rng.choice(["Yes", "No"], n_rows, p=[0.43, 0.57]), rng.choice(["Yes", "No"], n_rows, p=[0.18, 0.82]))
    internet = rng.choice(["Fiber optic", "DSL", "No"], n_rows, p=[0.45, 0.39, 0.16])
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.56, 0.24, 0.20])
    phone = rng.choice(["Yes", "No"], n_rows, p=[0.90, 0.10])
    def service(prob_yes): return np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_rows, p=[prob_yes, 1 - prob_yes]))
    security, backup = service(.31), service(.36)
    protection, support = service(.35), service(.30)
    streaming_tv, streaming_movies = service(.40), service(.41)
    multiple_lines = np.where(phone == "No", "No phone service", rng.choice(["Yes", "No"], n_rows, p=[.44, .56]))
    paperless = rng.choice(["Yes", "No"], n_rows, p=[.60, .40])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n_rows, p=[.34, .20, .23, .23])
    addons = sum(x == "Yes" for x in [security, backup, protection, support, streaming_tv, streaming_movies])
    monthly = 22 + (internet == "Fiber optic") * 42 + (internet == "DSL") * 22 + addons * 5 + (multiple_lines == "Yes") * 6 + rng.normal(0, 7, n_rows)
    monthly = np.round(np.clip(monthly, 18, 130), 2)
    total = np.round(np.maximum(0, tenure * monthly + rng.normal(0, 55, n_rows)), 2)
    tickets = np.clip(rng.poisson(0.7 + (internet == "Fiber optic") * .25 + (tenure < 8) * .2, n_rows), 0, 8)
    logit = (-1.75 + 1.25 * (contract == "Month-to-month") + .78 * (internet == "Fiber optic") + .65 * (payment == "Electronic check") + .20 * tickets + .018 * (monthly - 65) - .032 * tenure - .55 * (support == "Yes") - .35 * (security == "Yes") - .28 * (partner == "Yes") + .22 * senior)
    probability = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(n_rows) < probability, "Yes", "No")
    return pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], n_rows), "senior_citizen": senior,
        "partner": partner, "dependents": dependents, "tenure_months": tenure,
        "phone_service": phone, "multiple_lines": multiple_lines, "internet_service": internet,
        "online_security": security, "online_backup": backup, "device_protection": protection,
        "tech_support": support, "streaming_tv": streaming_tv, "streaming_movies": streaming_movies,
        "contract": contract, "paperless_billing": paperless, "payment_method": payment,
        "monthly_charges": monthly, "total_charges": total, "num_support_tickets": tickets, "churn": churn,
    })


def load_or_create_data(path: str | Path = "data/churn_customers.csv") -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_churn_data()
    frame.to_csv(path, index=False)
    return frame
