# Mineral Process AI Copilot

An ML decision-support app for a mineral processing plant. It predicts process outcomes from operating conditions, recommends better settings, and lets engineers search SOPs and incident logs in plain English.

> Built on a synthetic dataset (3,000 simulated runs) generated in `src/generate_data.py`. No real plant data is used.

## Features

**1. Process Copilot: prediction and recommendation**
- Four models predict recovery %, impurity %, energy use (kWh) and an operational risk flag from seven inputs: temperature, pH, flow rate, pressure, reagent dose, feed grade and particle size.
- A recommendation engine generates 81 candidate configurations around the current settings (temperature, pH, flow rate, reagent dose), scores each with a multi-objective function and returns the top-ranked one:

  `score = recovery − 2·impurity − 0.03·energy − 100·risk`

**2. Engineering Assistant: semantic search (retrieval)**
- SOPs, maintenance notes and incident logs are split into chunks, embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in a Chroma vector database.
- A question returns the 3 most relevant passages.

## Model selection

`src/train_model.py` trains linear, random forest and gradient boosting models for each target on an 80/20 split and keeps the best one.

| Target | Selected model | Test metric |
|---|---|---|
| Recovery % | Gradient boosting | R² = 0.80, MAE = 1.85 |
| Impurity % | Gradient boosting | R² = 0.44, MAE = 0.54 |
| Energy (kWh) | Linear regression | R² = 0.998, MAE = 0.33 |
| Risk flag | Random forest | Accuracy = 1.00 |

Notes:
- Impurity has a lower R² because the simulated noise term is large relative to the signal, so much of its variance can't be predicted.
- The risk flag is a deterministic threshold rule in the data generator, so tree models learn it exactly. The baseline logistic regression reaches 0.90 accuracy because the rule is non-linear.

## Project structure

```
app.py                  Streamlit UI
src/generate_data.py    Synthetic dataset generator
src/train_model.py      Trains, compares and saves models
src/recommend.py        Candidate search and scoring
src/rag_utils.py        Builds/loads the Chroma vector store
src/test_*.py           Quick sanity-check scripts
data/                   Dataset and engineering documents
models/                 Trained models (.pkl)
```

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py    # optional: regenerate data
python src/train_model.py      # optional: retrain models
streamlit run app.py
```

## Next steps
- Add an LLM step that answers questions from the retrieved passages, with citations.
- Evaluate retrieval with a labeled question set (recall@k).
- Replace the grid search with Bayesian optimization, and constrain recommendations to safe operating ranges.
