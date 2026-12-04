
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

DATA_FILE = (
    "MachineLearningCVE/"
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)

OLD_MODEL = "ids_model_v2.pkl"
NEW_MODEL = "ids_model_77_features.pkl"

print("Loading original model feature list...")
old_model = joblib.load(OLD_MODEL)

# Keep all original features except the unverified CWE feature
features = [
    f for f in old_model.feature_names_in_
    if f != "CWE Flag Count"
]

if len(features) != 77:
    raise ValueError(f"Expected 77 features, got {len(features)}")

print("Loading CIC-IDS2017 dataset...")
df = pd.read_csv(DATA_FILE, low_memory=False)
df.columns = df.columns.str.strip()

if "Label" not in df.columns:
    raise ValueError("Label column not found.")

missing = [f for f in features if f not in df.columns]
if missing:
    raise ValueError(f"Training columns missing: {missing}")

# Keep only BENIGN and DDoS records
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"].isin(["BENIGN", "DDoS"])].copy()

# Convert selected features to numeric
X = df[features].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

# Remove rows with invalid measurements
valid = X.notna().all(axis=1)
X = X.loc[valid]
y = df.loc[valid, "Label"].map({"BENIGN": 0, "DDoS": 1})

# Balanced sample: 30,000 records per class
data = pd.concat([X, y.rename("target")], axis=1)

counts = data["target"].value_counts()
print("\nAvailable class counts:")
print(counts)

if len(counts) != 2 or counts.min() < 30000:
    raise ValueError(
        "Not enough valid records for 30,000 samples per class."
    )

balanced = pd.concat([
    data[data["target"] == 0].sample(
        n=30000, random_state=42
    ),
    data[data["target"] == 1].sample(
        n=30000, random_state=42
    )
]).sample(frac=1, random_state=42)

X = balanced[features]
y = balanced["target"]

print("\nTraining records:", len(X))
print("Feature count:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

print("\n===== 77-FEATURE MODEL RESULTS =====")
print("Accuracy:", round(accuracy_score(y_test, predictions), 5))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["BENIGN", "DDoS"]
))
print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, probabilities[:, 1]), 5)
)

joblib.dump(model, NEW_MODEL)

print("\nSUCCESS!")
print("Saved model:", NEW_MODEL)
print("Saved feature count:", len(model.feature_names_in_))
