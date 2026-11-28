from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    accuracy_score,
    classification_report
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier
)

# ---------------------------
# Project paths
# ---------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_process_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ---------------------------
# Load dataset
# ---------------------------
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Could not find dataset at: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# Fix column naming inconsistency
df.rename(columns={"pH": "ph"}, inplace=True)

print("Loaded dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# ---------------------------
# Define features and targets
# ---------------------------
feature_cols = [
    "temperature",
    "ph",
    "flow_rate",
    "pressure",
    "reagent_dose",
    "feed_grade",
    "particle_size"
]

X = df[feature_cols]

targets_regression = {
    "recovery_pct": df["recovery_pct"],
    "impurity_pct": df["impurity_pct"],
    "energy_kwh": df["energy_kwh"]
}

target_classification = df["risk_flag"]

# ---------------------------
# One shared split for all targets
# ---------------------------
train_idx, test_idx = train_test_split(
    df.index, test_size=0.2, random_state=42
)

X_train = X.loc[train_idx]
X_test = X.loc[test_idx]

y_rec_train = targets_regression["recovery_pct"].loc[train_idx]
y_rec_test = targets_regression["recovery_pct"].loc[test_idx]

y_imp_train = targets_regression["impurity_pct"].loc[train_idx]
y_imp_test = targets_regression["impurity_pct"].loc[test_idx]

y_energy_train = targets_regression["energy_kwh"].loc[train_idx]
y_energy_test = targets_regression["energy_kwh"].loc[test_idx]

y_risk_train = target_classification.loc[train_idx]
y_risk_test = target_classification.loc[test_idx]

# ---------------------------
# Model factory functions
# ---------------------------
def get_regression_models():
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(random_state=42)
    }

def get_classification_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest_classifier": RandomForestClassifier(n_estimators=200, random_state=42),
        "gradient_boosting_classifier": GradientBoostingClassifier(random_state=42)
    }

# ---------------------------
# Helper function for regression
# ---------------------------
def train_and_select_best_regressor(target_name, y_train, y_test):
    best_model = None
    best_model_name = None
    best_r2 = float("-inf")

    print(f"\n{'=' * 50}")
    print(f"Training models for: {target_name}")
    print(f"{'=' * 50}")

    for model_name, model in get_regression_models().items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        print(model_name)
        print(f"  MAE: {mae:.3f}")
        print(f"  R^2: {r2:.3f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_model_name = model_name

    print(f"Best model for {target_name}: {best_model_name} (R^2={best_r2:.3f})")
    return best_model, best_model_name

# ---------------------------
# Helper function for classification
# ---------------------------
def train_and_select_best_classifier(y_train, y_test):
    best_model = None
    best_model_name = None
    best_acc = float("-inf")

    print(f"\n{'=' * 50}")
    print("Training models for: risk_flag")
    print(f"{'=' * 50}")

    for model_name, model in get_classification_models().items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)

        print(model_name)
        print(f"  Accuracy: {acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_model_name = model_name

    print(f"Best model for risk_flag: {best_model_name} (Accuracy={best_acc:.3f})")
    print("\nClassification report for best classifier:")
    best_preds = best_model.predict(X_test)
    print(classification_report(y_test, best_preds))

    return best_model, best_model_name

# ---------------------------
# Train best models
# ---------------------------
best_recovery_model, best_recovery_name = train_and_select_best_regressor(
    "recovery_pct", y_rec_train, y_rec_test
)

best_impurity_model, best_impurity_name = train_and_select_best_regressor(
    "impurity_pct", y_imp_train, y_imp_test
)

best_energy_model, best_energy_name = train_and_select_best_regressor(
    "energy_kwh", y_energy_train, y_energy_test
)

best_risk_model, best_risk_name = train_and_select_best_classifier(
    y_risk_train, y_risk_test
)

# ---------------------------
# Save models
# ---------------------------
joblib.dump(best_recovery_model, MODELS_DIR / "recovery_model.pkl")
joblib.dump(best_impurity_model, MODELS_DIR / "impurity_model.pkl")
joblib.dump(best_energy_model, MODELS_DIR / "energy_model.pkl")
joblib.dump(best_risk_model, MODELS_DIR / "risk_model.pkl")

print("\nSaved best models to models/")
print(f"Recovery model: {best_recovery_name}")
print(f"Impurity model: {best_impurity_name}")
print(f"Energy model: {best_energy_name}")
print(f"Risk model: {best_risk_name}")