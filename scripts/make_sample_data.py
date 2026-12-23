"""Create data/sample_transactions.csv: synthetic rows with the same columns as the Kaggle dataset.

No real transactions are used. Each V column is drawn from a normal distribution with
hand-set values, and fraud rows are shifted in the columns the Random Forest relies on most.
Fraud is set to 2% (vs. 0.17% in the real data) so a small file still has some to find.

Run from the repo root: python scripts/make_sample_data.py
"""
import numpy as np
import pandas as pd

N_ROWS = 2000
N_FRAUD = 40
V_COLS = [f"V{i}" for i in range(1, 29)]
V_STD = np.linspace(1.9, 0.4, 28)
FRAUD_SHIFT = {"V2": 3.0, "V3": -6.0, "V4": 4.0, "V7": -4.0, "V10": -5.0, "V11": 3.5,
               "V12": -6.0, "V14": -7.0, "V16": -4.0, "V17": -6.0}


def make_sample(seed=42):
    rng = np.random.default_rng(seed)
    is_fraud = np.zeros(N_ROWS, dtype=int)
    is_fraud[rng.choice(N_ROWS, N_FRAUD, replace=False)] = 1

    df = pd.DataFrame(rng.normal(0, V_STD, size=(N_ROWS, 28)), columns=V_COLS)
    # Some fraud is obvious and some is subtle, so vary how strong the shift is
    strength = rng.uniform(0.1, 1.3, N_ROWS) * is_fraud
    for col, shift in FRAUD_SHIFT.items():
        df[col] += shift * strength

    df.insert(0, "Time", np.sort(rng.integers(0, 172_800, N_ROWS)))
    df["Amount"] = rng.lognormal(mean=3.1, sigma=1.4, size=N_ROWS).round(2)
    df["Class"] = is_fraud
    return df.round(4)


if __name__ == "__main__":
    make_sample().to_csv("data/sample_transactions.csv", index=False)
    print("Saved data/sample_transactions.csv")
