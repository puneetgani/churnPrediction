# Telco Customer Churn Prediction

[![Python](https://img.shields.io/badge/python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

A CatBoost classifier and Streamlit app that estimate whether a telecom customer is likely to churn, using the public Telco Customer Churn dataset.

## Overview

`train_model.py` prepares the tabular features, holds out a stratified 20% test set, fits a CatBoost model (with a positive-class weight of 3), and writes `model/catboost_model.cbm`. `streamlitApp.py` loads that model and the same CSV so you can inspect the data, score customers, and view SHAP explanations.

## Features

- Training pipeline with `StratifiedShuffleSplit` and CatBoost categorical features
- Streamlit UI (`page_title` / title: “Telco Customer Churn Project”)
- SHAP-based explanation of model outputs
- A trained model is included so the app can run without retraining

## Tech stack

Python, CatBoost, pandas, NumPy, scikit-learn, Streamlit, SHAP, matplotlib, pyarrow, joblib.

## Project structure

```
.
├── streamlitApp.py
├── train_model.py
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv
└── model/catboost_model.cbm
```

## Setup

**Prerequisites:** Python 3 with pip.

```bash
git clone https://github.com/puneetgani/churnPrediction.git
cd churnPrediction
python -m venv .venv
source .venv/bin/activate
pip install streamlit catboost pandas numpy matplotlib shap scikit-learn pyarrow joblib
```

No API keys are required.

## Usage

```bash
streamlit run streamlitApp.py
```

To retrain the model (overwrites `model/catboost_model.cbm`):

```bash
pip install catboost pandas numpy scikit-learn
python train_model.py
```

## Data & models

The repository includes the public [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`) and a trained CatBoost model (`model/catboost_model.cbm`). Paths in the scripts are relative to the repo root.


Created by [Puneet Gani](https://github.com/puneetgani).
