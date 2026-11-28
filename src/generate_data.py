import os
import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 3000

# -----------------------
# Generate process inputs
# -----------------------

temperature = np.random.normal(85, 7, n_samples)
pH = np.random.normal(7, 0.5, n_samples)
flow_rate = np.random.normal(120, 12, n_samples)
pressure = np.random.normal(5.5, 0.9, n_samples)
reagent_dose = np.random.normal(50, 8, n_samples)
feed_grade = np.random.normal(2.5, 0.4, n_samples)
particle_size = np.random.normal(110, 15, n_samples)

# Recovery percentage
recovery_pct = (
    78
    + 0.18 * (temperature - 80)
    - 5.0 * np.abs(pH - 7.2)
    - 0.5 * np.abs(flow_rate - 118)
    + 0.22 * reagent_dose
    + 4.0 * feed_grade
    - 0.03 * particle_size
    + np.random.normal(0, 2.2, n_samples)
)

# Impurity percentage
impurity_pct = (
    6.5
    + 1.8 * np.abs(pH - 7.0)
    + 0.25 * np.maximum(pressure - 6.0, 0)
    + 0.015 * particle_size
    - 0.025 * reagent_dose
    + np.random.normal(0, 0.7, n_samples)
)

# Energy consumption
energy_kwh = (
    105
    + 1.4 * temperature
    + 6.5 * pressure
    + 0.18 * flow_rate
    + 0.03 * particle_size
    + np.random.normal(0, 0.4, n_samples)
)

# Risk rules: unsafe or unstable operating regions
risk_flag = (
    (temperature > 98)
    | (pressure > 7.4)
    | (pH < 6.2)
    | (pH > 8.2)
    | (flow_rate > 150)
).astype(int)

# Clip values into realistic ranges
recovery_pct = np.clip(recovery_pct, 45, 96)
impurity_pct = np.clip(impurity_pct, 1.5, 18)
energy_kwh = np.clip(energy_kwh, 90, 320)

df = pd.DataFrame({
    "temperature": temperature.round(2),
    "pressure": pressure.round(2),
    "flow_rate": flow_rate.round(2),
    "pH": pH.round(2),
    "reagent_dose": reagent_dose.round(2),
    "feed_grade": feed_grade.round(2),
    "particle_size": particle_size.round(2),
    "recovery_pct": recovery_pct.round(2),
    "impurity_pct": impurity_pct.round(2),
    "energy_kwh": energy_kwh.round(2),
    "risk_flag": risk_flag.round(2),
})

os.makedirs("data", exist_ok=True)
output_path = "data/synthetic_process_data.csv"
df.to_csv(output_path, index=False)

print(f"Saved synthetic dataset to: {output_path}")
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nSummary stats:")
print(df.describe())
