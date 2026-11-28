from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_process_data.csv"

FEATURE_COLS = [
    "temperature",
    "ph",
    "flow_rate",
    "pressure",
    "reagent_dose",
    "feed_grade",
    "particle_size",
]


def train_models():
    """
    Train the four models selected by src/train_model.py on the full dataset.

    Training takes a few seconds, so the app does this at startup instead of
    loading .pkl files, which only load reliably with the exact scikit-learn
    version that saved them.
    """
    df = pd.read_csv(DATA_PATH).rename(columns={"pH": "ph"})
    X = df[FEATURE_COLS]

    recovery = GradientBoostingRegressor(random_state=42).fit(X, df["recovery_pct"])
    impurity = GradientBoostingRegressor(random_state=42).fit(X, df["impurity_pct"])
    energy = LinearRegression().fit(X, df["energy_kwh"])
    risk = RandomForestClassifier(n_estimators=200, random_state=42).fit(X, df["risk_flag"])

    return recovery, impurity, energy, risk