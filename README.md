# Titanic ML with Streamlit

End-to-end ML pipeline (EDA → modeling → app → deploy) for the Titanic survival prediction task.

## Quickstart

1. **Clone or download** this project folder.
2. Create a virtual env and install deps:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Put your dataset as `data/titanic.csv` (Kaggle) **or** use the included `data/sample_titanic.csv` for testing.
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Data

- Preferred: Kaggle **Titanic - Machine Learning from Disaster**. Save as `data/titanic.csv` (common columns: `Survived,Pclass,Sex,Age,SibSp,Parch,Fare,Embarked`).
- For quick testing, we include a small `data/sample_titanic.csv`.

## Train a model (outside the app)

```bash
python scripts/train_model.py
```

This saves `model.pkl` in the project root.

## Deploy to Streamlit Cloud

1. Create a **public GitHub repo** and push this project.
2. Go to **streamlit.io → Deploy an app**, connect your GitHub, pick `app.py` as the entry file.
3. Set Python version (3.10+ recommended) and **`requirements.txt`**.
4. Click **Deploy**. After it builds, you’ll get a public URL.

## Project Structure
```text
your-project/
├── app.py
├── requirements.txt
├── model.pkl                 # created after training
├── data/
│   ├── sample_titanic.csv
│   └── titanic.csv           # (optional) full dataset from Kaggle
├── notebooks/
│   └── model_training.ipynb
├── scripts/
│   ├── train_model.py
│   └── download_data.py
└── README.md
```

## Notes
- If your trained model exceeds 100MB, use **Git LFS**.
- The Streamlit app can also re-train and save `model.pkl`.