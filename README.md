# Cardiovascular Disease Detection System

End-to-end ML project: EDA -> cleaning -> feature engineering -> model comparison with
hyperparameter tuning -> threshold selection -> evaluation -> REST API + web demo.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Download **Heart Failure Prediction** (`heart.csv`, 918 rows) from Kaggle
(dataset by fedesoriano) and save it as `data/heart.csv`.

Columns: Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG,
MaxHR, ExerciseAngina, Oldpeak, ST_Slope, HeartDisease (target).

## Run

```bash
python -m src.eda                 # plots + summary -> outputs/eda/
python -m src.train               # tune 4 models, pick best, evaluate -> outputs/
python -m src.train --n-iter 50   # more thorough search
python -m pytest -q               # tests (use synthetic data, not your dataset)

streamlit run app.py              # web demo
uvicorn api.main:app --reload     # REST API, docs at http://127.0.0.1:8000/docs
python -m src.predict '{"Age":58,"Sex":"M","ChestPainType":"ASY","RestingBP":140,"Cholesterol":240,"FastingBS":1,"RestingECG":"ST","MaxHR":110,"ExerciseAngina":"Y","Oldpeak":2.0,"ST_Slope":"Flat"}'
```

## Structure

```
data/heart.csv          dataset (you add)
src/config.py           paths, columns, seeds, target recall
src/data.py             load, validate, clean, stratified split
src/features.py         engineered features + preprocessing
src/models.py           4 models + hyperparameter search spaces
src/train.py            tuning, comparison, threshold, learning curve, save
src/evaluate.py         metrics, bootstrap CI, ROC/PR, calibration, importance
src/predict.py          inference
api/main.py             FastAPI service
app.py                  Streamlit UI
tests/                  pytest suite (synthetic data in tests/synth.py)
outputs/                model.joblib, metrics.json, all plots
```

## Method summary (for the report)

1. **Data cleaning:** duplicates removed; 0 in Cholesterol/RestingBP treated as missing
   (median-imputed inside the pipeline, plus a `Chol_Missing` flag).
2. **Features:** `HR_Pct_Max` = MaxHR / (220 - Age); one-hot encoding; scaling.
3. **Split:** 80/20 stratified; the test set is touched only once, at the end.
4. **Model selection:** Logistic Regression, Random Forest, Gradient Boosting, SVM,
   each tuned by randomized search with 5-fold stratified CV (ROC-AUC).
5. **Threshold:** chosen on out-of-fold training predictions to reach >= 90% recall,
   since missing a diseased patient costs more than a false alarm.
6. **Evaluation:** accuracy, precision, recall, specificity, F1, ROC-AUC (95% bootstrap CI),
   PR-AUC, Brier score, calibration curve, permutation importance, learning curve.

## Limitations

Small public dataset, merged from several clinics; no external validation.
Educational use only, not a medical device.
