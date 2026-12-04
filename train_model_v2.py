
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = (
    BASE_DIR / "MachineLearningCVE" /
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)

# Save separately. Do not overwrite the old model.
MODEL_FILE = BASE_DIR / "ids_model_v2.pkl"

print("Loading dataset...", flush=True)

df = pd.read_csv(DATA_FILE, low_memory=False)
df.columns = df.columns.str.strip()
df["Label"] = df["Label"].astype(str).str.strip()

# Keep only the two classes supported by this model
df = df[df["Label"].isin(["BENIGN", "DDoS"])].copy()

# Convert features to numeric values
X = df.drop(columns=["Label"])
X = X.apply(pd.to_numeric, errors="coerce")

# Replace invalid values
X = X.replace([float("inf"), float("-inf")], float("nan"))

# Remove rows with invalid features
valid = X.notna().all(axis=1)
X = X.loc[valid]

y = df.loc[valid, "Label"].map({
    "BENIGN": 0,
    "DDoS": 1
}).astype(int)

print("Clean dataset:", X.shape, flush=True)
print("Class distribution:")
print(y.value_counts())

# Balanced sample
sample_size = min(60000, len(X))
per_class = sample_size // 2

sample_indices = []

for label in [0, 1]:
    indices = y[y == label].index

    if len(indices) < per_class:
        raise ValueError(
            f"Not enough records for class {label}"
        )

    sample_indices.extend(
        X.loc[indices].sample(
            n=per_class,
            random_state=42
        ).index
    )

X_sample = X.loc[sample_indices]
y_sample = y.loc[sample_indices]

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X_sample,
    y_sample,
    test_size=0.2,
    random_state=42,
    stratify=y_sample
)

print("\nTraining improved Random Forest...", flush=True)

model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\n===== MODEL EVALUATION =====")

print(
    "\nAccuracy:",
    round(accuracy_score(y_test, predictions), 4)
)

print(
    "\nROC-AUC:",
    round(roc_auc_score(y_test, probabilities), 4)
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["BENIGN", "DDoS"],
    zero_division=0
))

cm = confusion_matrix(y_test, predictions, labels=[0, 1])
print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()
false_positive_rate = fp / (fp + tn) if (fp + tn) else 0

print(
    "\nFalse Positive Rate:",
    round(false_positive_rate, 4)
)

# Save new model
joblib.dump(model, MODEL_FILE)

print("\nImproved model saved:", MODEL_FILE)
print("Training completed!")
