import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_CSV = os.path.join(BASE_DIR, "data", "heart-disease.csv")

# 1. Dataset loading (local bundled CSV first, GitHub fallback)
url = "https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv"
backup_url = "https://raw.githubusercontent.com/ageron/data/main/heart/heart.csv"

if os.path.exists(LOCAL_CSV):
    print(f"Loading bundled dataset from {LOCAL_CSV}...")
    df = pd.read_csv(LOCAL_CSV)
else:
    try:
        print("Downloading Cleveland Heart Disease dataset...")
        df = pd.read_csv(url)
    except Exception:
        df = pd.read_csv(backup_url)
    os.makedirs(os.path.dirname(LOCAL_CSV), exist_ok=True)
    df.to_csv(LOCAL_CSV, index=False)

print(f"Dataset successfully loaded! Shape: {df.shape}")

X = df.drop(columns=["target"])
y = df["target"]

# 2. Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scaling continuous features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Models initialize
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.05, eval_metric="logloss", random_state=42)
}

results = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n--- Model Training & Cross-Validation Comparison ---")
for name, model in models.items():
    if name == "Logistic Regression":
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="roc_auc")
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    rec = recall_score(y_test, preds)
    roc = roc_auc_score(y_test, probs)

    results[name] = {"model": model, "roc": roc, "accuracy": acc, "recall": rec}
    print(f"\n{name}:")
    print(f"  5-Fold CV ROC-AUC: {cv_scores.mean():.4f}")
    print(f"  Test Accuracy:    {acc:.4f}")
    print(f"  Test Recall:      {rec:.4f}")
    print(f"  Test ROC-AUC:     {roc:.4f}")

# 5. Best model save (Random Forest)
best_model = results["Random Forest"]["model"]

joblib.dump(best_model, os.path.join(BASE_DIR, "heart_model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "scaler.pkl"))
joblib.dump(list(X.columns), os.path.join(BASE_DIR, "feature_columns.pkl"))
print("\n[SUCCESS] Model, Scaler, and Features saved successfully!")