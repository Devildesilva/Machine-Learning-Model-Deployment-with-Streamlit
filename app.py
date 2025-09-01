import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from io import StringIO
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

st.set_page_config(page_title="Titanic ML with Streamlit", layout="wide")

# -------------------------- Helpers --------------------------

@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def ensure_dataset() -> pd.DataFrame:
    default_path = "data/titanic.csv"
    fallback_path = "data/sample_titanic.csv"
    if os.path.exists(default_path):
        return load_csv(default_path)
    elif os.path.exists(fallback_path):
        return load_csv(fallback_path)
    else:
        st.error("No dataset found. Upload a CSV with Titanic-like columns.")
        return pd.DataFrame()

def expected_columns():
    return ["Survived","Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"]

def preprocess_definition():
    numeric = ["Age","SibSp","Parch","Fare","Pclass"]
    categorical = ["Sex","Embarked"]
    num = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])

def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42)
    }

def validate_columns(df: pd.DataFrame):
    miss = [c for c in expected_columns() if c not in df.columns]
    if miss:
        st.error(f"Missing required columns: {miss}")
        return False
    return True

# -------------------------- Sidebar --------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["About", "Data Explorer", "Visualizations", "Train & Evaluate", "Predict"])

st.sidebar.markdown("---")
st.sidebar.subheader("Data source")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"], help="Optional. Must have standard Titanic columns.")
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.sidebar.error(f"Failed to read CSV: {e}")
        df = ensure_dataset()
else:
    df = ensure_dataset()

if df.empty is False and not validate_columns(df):
    df = pd.DataFrame()

# -------------------------- About --------------------------
if page == "About":
    st.title("🚢 Titanic Survival Prediction")
    st.write("""
    This app demonstrates a complete ML pipeline: EDA → modeling → evaluation → prediction.
    Use the sidebar to explore data, visualize, train models with cross-validation, and make predictions.
    """)
    st.info("Tip: Upload your full `titanic.csv` to work with more data. The app falls back to a small sample.")

# -------------------------- Data Explorer --------------------------
if page == "Data Explorer":
    st.title("📊 Data Explorer")
    if df.empty:
        st.warning("Please upload a dataset or add one to the data/ folder.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", len(df))
        c2.metric("Columns", df.shape[1])
        c3.metric("Missing (%)", f"{df.isna().mean().mean()*100:.2f}")

        with st.expander("Preview data", expanded=True):
            st.dataframe(df.head(20), use_container_width=True)

        with st.expander("Column types"):
            dtypes = pd.DataFrame(df.dtypes, columns=["dtype"]).reset_index().rename(columns={"index":"column"})
            st.dataframe(dtypes, use_container_width=True)

        st.subheader("Interactive filter")
        col1, col2, col3, col4 = st.columns(4)
        sex = col1.multiselect("Sex", sorted(df["Sex"].dropna().unique().tolist()))
        embarked = col2.multiselect("Embarked", sorted(df["Embarked"].dropna().unique().tolist()))
        pclass = col3.multiselect("Pclass", sorted(df["Pclass"].dropna().unique().tolist()))
        survived = col4.multiselect("Survived", sorted(df["Survived"].dropna().unique().tolist()))
        mask = pd.Series(True, index=df.index)
        if sex: mask &= df["Sex"].isin(sex)
        if embarked: mask &= df["Embarked"].isin(embarked)
        if pclass: mask &= df["Pclass"].isin(pclass)
        if survived: mask &= df["Survived"].isin(survived)
        st.dataframe(df[mask].head(50), use_container_width=True)

# -------------------------- Visualizations --------------------------
if page == "Visualizations":
    st.title("📈 Visualizations")
    if df.empty:
        st.warning("Please upload a dataset or add one to the data/ folder.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Survival by Sex")
            fig = px.histogram(df, x="Sex", color="Survived", barmode="group")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("Fare Distribution")
            fig = px.histogram(df, x="Fare", nbins=30)
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.subheader("Age vs Fare (colored by Survived)")
            fig = px.scatter(df, x="Age", y="Fare", color=df["Survived"].astype(str), opacity=0.7)
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            st.subheader("Pclass vs Survived")
            fig = px.histogram(df, x="Pclass", color="Survived", barmode="group")
            st.plotly_chart(fig, use_container_width=True)

# -------------------------- Train & Evaluate --------------------------
if page == "Train & Evaluate":
    st.title("🛠️ Train & Evaluate")
    if df.empty:
        st.warning("Please upload a dataset or add one to the data/ folder.")
    else:
        if validate_columns(df):
            X = df.drop("Survived", axis=1)
            y = df["Survived"]

            models = build_models()
            model_name = st.selectbox("Choose model", list(models.keys()))
            cv_splits = st.slider("CV folds", 3, 10, 5)
            prep = preprocess_definition()
            pipe = Pipeline([("prep", prep), ("model", models[model_name])])

            if st.button("Run cross-validation"):
                with st.spinner("Training..."):
                    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
                    acc = cross_val_score(pipe, X, y, cv=skf, scoring="accuracy")
                    f1 = cross_val_score(pipe, X, y, cv=skf, scoring="f1")
                st.success("Done!")
                st.write(f"**Accuracy (mean ± std):** {acc.mean():.3f} ± {acc.std():.3f}")
                st.write(f"**F1 (mean ± std):** {f1.mean():.3f} ± {f1.std():.3f}")

            if st.button("Fit on full data and save model.pkl"):
                with st.spinner("Fitting on full data..."):
                    pipe.fit(X, y)
                    joblib.dump(pipe, "model.pkl")
                st.success("Saved best pipeline to model.pkl")

            # Hold-out evaluation preview
            st.subheader("Hold-out evaluation")
            test_size = st.slider("Test size", 0.1, 0.5, 0.2)
            random_state = st.number_input("Random state", value=42)
            if st.button("Train/Test split and evaluate"):
                with st.spinner("Training..."):
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=int(random_state))
                    pipe.fit(X_train, y_train)
                    preds = pipe.predict(X_test)
                    proba = pipe.predict_proba(X_test)[:,1] if hasattr(pipe, "predict_proba") else None
                    cm = confusion_matrix(y_test, preds)
                    acc = accuracy_score(y_test, preds)
                    prec = precision_score(y_test, preds, zero_division=0)
                    rec = recall_score(y_test, preds, zero_division=0)
                    f1 = f1_score(y_test, preds, zero_division=0)
                    st.write({"accuracy":acc, "precision":prec, "recall":rec, "f1":f1})
                    fig = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual", color="Count"))
                    fig.update_layout(title="Confusion Matrix")
                    st.plotly_chart(fig, use_container_width=True)
                    if proba is not None:
                        fpr, tpr, thr = roc_curve(y_test, proba)
                        auc = roc_auc_score(y_test, proba)
                        roc_fig = go.Figure()
                        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC'))
                        roc_fig.add_shape(type='line', x0=0, y0=0, x1=1, y1=1)
                        roc_fig.update_layout(title=f"ROC Curve (AUC={auc:.3f})", xaxis_title="FPR", yaxis_title="TPR")
                        st.plotly_chart(roc_fig, use_container_width=True)

# -------------------------- Predict --------------------------
if page == "Predict":
    st.title("🔮 Predict")
    # Load model if exists
    model = None
    if os.path.exists("model.pkl"):
        try:
            model = joblib.load("model.pkl")
        except Exception as e:
            st.error(f"Failed to load model.pkl: {e}")

    st.write("""Provide feature values and get a prediction in real-time.
    If no `model.pkl` is found, the app will use a default Logistic Regression pipeline trained on the current data.")""")

    # User inputs
    col1, col2, col3, col4 = st.columns(4)
    pclass = col1.selectbox("Pclass", [1,2,3], index=2)
    sex = col2.selectbox("Sex", ["male","female"], index=0)
    age = col3.number_input("Age", min_value=0.0, max_value=100.0, value=29.0, step=1.0)
    sibsp = col4.number_input("SibSp", min_value=0, max_value=8, value=0, step=1)
    col5, col6, col7 = st.columns(3)
    parch = col5.number_input("Parch", min_value=0, max_value=8, value=0, step=1)
    fare = col6.number_input("Fare", min_value=0.0, max_value=600.0, value=32.2, step=0.1)
    embarked = col7.selectbox("Embarked", ["S","C","Q"], index=0)

    row = pd.DataFrame([{
        "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
        "Parch": parch, "Fare": fare, "Embarked": embarked
    }])

    if st.button("Predict"):
        # default model if none
        if model is None:
            st.info("No model.pkl found. Training a quick default model...")
            data = ensure_dataset()
            if data.empty or not validate_columns(data):
                st.error("Cannot train default model without a valid dataset.")
            else:
                X = data.drop("Survived", axis=1)
                y = data["Survived"]
                prep = preprocess_definition()
                default_pipe = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))])
                default_pipe.fit(X, y)
                proba = default_pipe.predict_proba(row)[:,1][0]
                pred = int(proba >= 0.5)
                st.success(f"Prediction: **{pred}** (probability of survival: {proba:.3f})")
        else:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(row)[:,1][0]
                pred = int(proba >= 0.5)
                st.success(f"Prediction: **{pred}** (probability of survival: {proba:.3f})")
            else:
                pred = int(model.predict(row)[0])
                st.success(f"Prediction: **{pred}**")