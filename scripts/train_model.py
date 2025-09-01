import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score
import joblib
import os

DATA_PATH = "data/titanic.csv"  # change to sample_titanic.csv for demo

def load_data(path):
    df = pd.read_csv(path)
    # Standardize expected columns if present
    needed = ["Survived","Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[needed].copy()

def build_preprocess():
    numeric = ["Age","SibSp","Parch","Fare","Pclass"]
    categorical = ["Sex","Embarked"]
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric),
            ("cat", categorical_transformer, categorical)
        ]
    )

def train_models(X, y, preprocessor):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, n_jobs=None),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42)
    }
    results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        acc = cross_val_score(pipe, X, y, cv=skf, scoring="accuracy")
        f1 = cross_val_score(pipe, X, y, cv=skf, scoring="f1")
        results[name] = {"acc_cv_mean": acc.mean(), "f1_cv_mean": f1.mean(), "pipe": pipe}
    return results

if __name__ == "__main__":
    path = DATA_PATH if os.path.exists(DATA_PATH) else "data/sample_titanic.csv"
    df = load_data(path)
    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    preprocessor = build_preprocess()
    results = train_models(X, y, preprocessor)
    best_name = max(results, key=lambda k: results[k]["f1_cv_mean"])
    best_pipe = results[best_name]["pipe"]
    best_pipe.fit(X, y)

    joblib.dump(best_pipe, "model.pkl")
    print("Saved best model to model.pkl")
    print("CV scores:", {k: (v['acc_cv_mean'], v['f1_cv_mean']) for k,v in results.items()})