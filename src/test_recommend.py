from pathlib import Path
import joblib
from recommend import generate_recommendations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

recovery_model = joblib.load(MODELS_DIR / "recovery_model.pkl")
impurity_model = joblib.load(MODELS_DIR / "impurity_model.pkl")
energy_model = joblib.load(MODELS_DIR / "energy_model.pkl")
risk_model = joblib.load(MODELS_DIR / "risk_model.pkl")

sample_input = {
    "temperature": 92.0,
    "ph": 6.7,
    "flow_rate": 130.0,
    "pressure": 6.2,
    "reagent_dose": 45.0,
    "feed_grade": 2.4,
    "particle_size": 115.0
}

results = generate_recommendations(
    sample_input,
    recovery_model,
    impurity_model,
    energy_model,
    risk_model
)

print("Baseline:")
print(results["baseline"])

print("\nRecommended Settings:")
print(results["recommended_settings"])

print("\nRecommended Outcomes:")
print(results["recommended_outcomes"])