"""
save_model.py
Run this script once to train the RandomForest model and save the pkl artifacts.
Place this file alongside your SEER Breast Cancer Dataset .csv
"""

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ── 1. Load & clean ──────────────────────────────────────────────────────────
df = pd.read_csv("SEER Breast Cancer Dataset .csv")
df.columns = df.columns.str.strip()
df = df.drop(columns=["Unnamed: 3"], errors="ignore")

df["Grade"] = df["Grade"].replace({
    "Well differentiated; Grade I":           "Grade I",
    "Moderately differentiated; Grade II":    "Grade II",
    "Poorly differentiated; Grade III":       "Grade III",
    "Undifferentiated; anaplastic; Grade IV": "Grade IV",
})
df["Race"] = df["Race"].replace({
    "Other (American Indian/AK Native, Asian/Pacific Islander)": "Others"
})
df["Marital Status"] = df["Marital Status"].replace({
    "Married (including common law)": "Married",
    "Single (never married)":         "Single",
})

# ── 2. Encode target ─────────────────────────────────────────────────────────
df["Status"] = df["Status"].map({"Alive": 1, "Dead": 0})

# ── 3. One-hot encode ────────────────────────────────────────────────────────
df = pd.get_dummies(df)

X = df.drop("Status", axis=1)
y = df["Status"]

feature_names = list(X.columns)   # ← saved so the app can reindex inputs

# ── 4. Train/test split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ── 5. Train best model (RandomForest) ───────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"Train accuracy : {model.score(X_train, y_train):.4f}")
print(f"Test  accuracy : {model.score(X_test,  y_test):.4f}")

# ── 6. Save artifacts ─────────────────────────────────────────────────────────
with open("model.pkl",         "wb") as f: pickle.dump(model,        f)
with open("feature_names.pkl", "wb") as f: pickle.dump(feature_names, f)

print("\n✅  Saved  model.pkl  and  feature_names.pkl")
