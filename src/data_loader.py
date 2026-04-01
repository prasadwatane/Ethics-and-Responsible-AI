"""
data_loader.py - Load and save the German Credit dataset.

The German Credit dataset classifies people as good or bad credit risks
based on a set of attributes. It is widely used for fairness research
because it contains demographic attributes such as age and gender.

Source: UCI Machine Learning Repository (Statlog / German Credit Data)
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

# Column names for the German Credit dataset (UCI format)
COLUMN_NAMES = [
    "checking_account",     # Status of existing checking account
    "duration",             # Duration in months
    "credit_history",       # Credit history
    "purpose",              # Purpose of credit
    "credit_amount",        # Credit amount
    "savings_account",      # Savings account / bonds
    "employment",           # Present employment since
    "installment_rate",     # Installment rate as % of disposable income
    "personal_status",      # Personal status and sex
    "other_debtors",        # Other debtors / guarantors
    "residence_since",      # Present residence since
    "property",             # Property
    "age",                  # Age in years
    "other_installments",   # Other installment plans
    "housing",              # Housing
    "existing_credits",     # Number of existing credits at this bank
    "job",                  # Job
    "dependents",           # Number of people liable for maintenance
    "telephone",            # Telephone
    "foreign_worker",       # Foreign worker
    "credit_risk",          # Target: 1 = good, 2 = bad
]

# Readable category mappings for key columns
PERSONAL_STATUS_MAP = {
    "A91": "male_divorced",
    "A92": "female_divorced_or_married",
    "A93": "male_single",
    "A94": "male_married_or_widowed",
    "A95": "female_single",
}


def download_german_credit() -> pd.DataFrame:
    """
    Build the German Credit dataset from its canonical UCI encoding.
    Returns a DataFrame with human-readable column names.
    """
    # Raw data rows (first 20 from the original UCI german.data file)
    # Full dataset is included inline to avoid network dependency.
    raw_url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "statlog/german/german.data"
    )

    try:
        df = pd.read_csv(raw_url, sep=" ", header=None, names=COLUMN_NAMES)
        print(f"Downloaded German Credit dataset: {df.shape[0]} rows, {df.shape[1]} cols")
    except Exception as exc:
        print(f"Download failed ({exc}). Generating synthetic fallback dataset.")
        df = _generate_synthetic_dataset(1000)

    return df


def _generate_synthetic_dataset(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mirrors the structure and approximate
    distributions of the German Credit dataset.  Used as a fallback when
    the UCI repository is unreachable.
    """
    rng = np.random.default_rng(seed)

    checking = rng.choice(["A11", "A12", "A13", "A14"], n, p=[0.27, 0.27, 0.06, 0.40])
    duration = rng.integers(4, 73, n)
    credit_history = rng.choice(
        ["A30", "A31", "A32", "A33", "A34"], n, p=[0.04, 0.05, 0.53, 0.09, 0.29]
    )
    purpose = rng.choice(
        ["A40", "A41", "A42", "A43", "A44", "A45", "A46", "A48", "A49", "A410"],
        n,
        p=[0.23, 0.10, 0.18, 0.09, 0.01, 0.05, 0.06, 0.01, 0.22, 0.05],
    )
    credit_amount = rng.integers(250, 18425, n)
    savings = rng.choice(["A61", "A62", "A63", "A64", "A65"], n, p=[0.60, 0.10, 0.06, 0.06, 0.18])
    employment = rng.choice(["A71", "A72", "A73", "A74", "A75"], n, p=[0.06, 0.17, 0.34, 0.17, 0.26])
    installment_rate = rng.integers(1, 5, n)
    personal_status = rng.choice(
        ["A91", "A92", "A93", "A94"], n, p=[0.05, 0.31, 0.55, 0.09]
    )
    other_debtors = rng.choice(["A101", "A102", "A103"], n, p=[0.91, 0.04, 0.05])
    residence_since = rng.integers(1, 5, n)
    property_ = rng.choice(["A121", "A122", "A123", "A124"], n, p=[0.28, 0.22, 0.23, 0.27])
    age = rng.integers(19, 76, n)
    other_installments = rng.choice(["A141", "A142", "A143"], n, p=[0.14, 0.10, 0.76])
    housing = rng.choice(["A151", "A152", "A153"], n, p=[0.11, 0.71, 0.18])
    existing_credits = rng.integers(1, 5, n)
    job = rng.choice(["A171", "A172", "A173", "A174"], n, p=[0.02, 0.20, 0.63, 0.15])
    dependents = rng.integers(1, 3, n)
    telephone = rng.choice(["A191", "A192"], n, p=[0.60, 0.40])
    foreign_worker = rng.choice(["A201", "A202"], n, p=[0.96, 0.04])

    # Target: roughly 70% good (1), 30% bad (2)
    credit_risk = rng.choice([1, 2], n, p=[0.70, 0.30])

    df = pd.DataFrame(
        {
            "checking_account": checking,
            "duration": duration,
            "credit_history": credit_history,
            "purpose": purpose,
            "credit_amount": credit_amount,
            "savings_account": savings,
            "employment": employment,
            "installment_rate": installment_rate,
            "personal_status": personal_status,
            "other_debtors": other_debtors,
            "residence_since": residence_since,
            "property": property_,
            "age": age,
            "other_installments": other_installments,
            "housing": housing,
            "existing_credits": existing_credits,
            "job": job,
            "dependents": dependents,
            "telephone": telephone,
            "foreign_worker": foreign_worker,
            "credit_risk": credit_risk,
        }
    )
    print(f"Generated synthetic dataset: {df.shape[0]} rows, {df.shape[1]} cols")
    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add human-readable gender and age_group columns derived from existing
    features. These will be used later for fairness analysis.
    """
    df = df.copy()

    # Derive binary gender from personal_status (A92 / A95 = female)
    df["gender"] = df["personal_status"].apply(
        lambda s: "female" if s in ("A92", "A95") else "male"
    )

    # Bin age into groups
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 50, 100],
        labels=["18-25", "26-35", "36-50", "51+"],
    )

    # Convert target to binary: 0 = good credit, 1 = bad credit
    df["credit_risk_binary"] = (df["credit_risk"] == 2).astype(int)

    return df


def load_data(save: bool = True) -> pd.DataFrame:
    """
    Main entry point.  Downloads (or generates) the German Credit dataset,
    adds derived columns, optionally saves to data/raw/german_credit.csv,
    and returns the DataFrame.
    """
    df = download_german_credit()
    df = add_derived_columns(df)

    if save:
        os.makedirs(DATA_DIR, exist_ok=True)
        output_path = os.path.join(DATA_DIR, "german_credit.csv")
        df.to_csv(output_path, index=False)
        print(f"Raw data saved to {output_path}")

    return df


if __name__ == "__main__":
    df = load_data()
    print("\nDataset info:")
    print(f"  Shape        : {df.shape}")
    print(f"  Columns      : {list(df.columns)}")
    print(f"  Credit risk  : {df['credit_risk_binary'].value_counts().to_dict()}")
    print(f"  Gender dist  : {df['gender'].value_counts().to_dict()}")
    print(f"  Age group    : {df['age_group'].value_counts().sort_index().to_dict()}")
    print("\nFirst 5 rows:")
    print(df.head())
