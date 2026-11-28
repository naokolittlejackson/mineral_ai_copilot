import pandas as pd


def generate_recommendations(
    input_data,
    recovery_model,
    impurity_model,
    energy_model,
    risk_model
):
    """
    Predict baseline outcomes and recommend improved settings.
    """

    base_df = pd.DataFrame([input_data])

    base_recovery = recovery_model.predict(base_df)[0]
    base_impurity = impurity_model.predict(base_df)[0]
    base_energy = energy_model.predict(base_df)[0]
    base_risk = risk_model.predict(base_df)[0]

    candidates = []

    for temp_delta in [-3, 0, 3]:
        for ph_delta in [-0.2, 0, 0.2]:
            for flow_delta in [-5, 0, 5]:
                for dose_delta in [-5, 0, 5]:

                    candidate = input_data.copy()

                    candidate["temperature"] += temp_delta
                    candidate["ph"] += ph_delta
                    candidate["flow_rate"] += flow_delta
                    candidate["reagent_dose"] += dose_delta

                    candidate_df = pd.DataFrame([candidate])

                    pred_recovery = recovery_model.predict(candidate_df)[0]
                    pred_impurity = impurity_model.predict(candidate_df)[0]
                    pred_energy = energy_model.predict(candidate_df)[0]
                    pred_risk = risk_model.predict(candidate_df)[0]

                    risk_penalty = 100 if pred_risk == 1 else 0

                    score = (
                        pred_recovery
                        - (2.0 * pred_impurity)
                        - (0.03 * pred_energy)
                        - risk_penalty
                    )

                    candidates.append({
                        "candidate": candidate,
                        "pred_recovery": pred_recovery,
                        "pred_impurity": pred_impurity,
                        "pred_energy": pred_energy,
                        "pred_risk": pred_risk,
                        "score": score
                    })

    best = sorted(candidates, key=lambda x: x["score"], reverse=True)[0]

    return {
        "baseline": {
            "recovery_pct": float(round(base_recovery, 2)),
            "impurity_pct": float(round(base_impurity, 2)),
            "energy_kwh": float(round(base_energy, 2)),
            "risk_flag": int(base_risk)
        },
        "recommended_settings": {
            key: float(round(value, 2)) if isinstance(value, float) else value
            for key, value in best["candidate"].items()
        },
        "recommended_outcomes": {
            "recovery_pct": float(round(best["pred_recovery"], 2)),
            "impurity_pct": float(round(best["pred_impurity"], 2)),
            "energy_kwh": float(round(best["pred_energy"], 2)),
            "risk_flag": int(best["pred_risk"])
        }
    }