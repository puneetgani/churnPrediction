# Telco Customer Churn Prediction

A CatBoost classifier and Streamlit app that predict whether a telecom customer is likely to churn, using the public [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset.

## What’s here

- `train_model.py` — trains the model and writes `model/catboost_model.cbm`
- `streamlitApp.py` — interactive app with predictions and SHAP explanations
- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — the public dataset
- `model/catboost_model.cbm` — a trained model so the app can run without retraining

## Run the app

```bash
python -m venv .venv
source .venv/bin/activate
pip install streamlit catboost pandas numpy matplotlib shap scikit-learn pyarrow joblib
streamlit run streamlitApp.py
```

To retrain the model:

```bash
pip install catboost pandas numpy scikit-learn
python train_model.py
```
