
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "MachineLearningCVE" / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
OLD_MODEL = BASE_DIR / "ids_model_v2.pkl"
REDUCED_MODEL = BASE_DIR / "ids_model_34_features.pkl"

print("Loading dataset...", flush=True)

# Load original model only to get its exact feature schema
old_model = joblib.load(OLD_MODEL)
all_features = list(old_model.feature_names_in_)

df = pd.read_csv(DATA_FILE, low_memory=False)
df.columns = df.columns.str.strip()
df["Label"] = df["Label"].astype(str).str.strip()

df = df[df["Label"].isin(["BENIGN", "DDoS"])].copy()

missing = [f for f in all_features if f not in df.columns]
if missing:
    raise ValueError(f"Missing model features: {missing}")

X = df[all_features].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

valid = X.notna().all(axis=1)
X = X.loc[valid]

y = df.loc[valid, "Label"].map({
    "BENIGN": 0,
    "DDoS": 1
}).astype(int)

# Balanced sample
per_class = min(30000, int(y.value_counts().min()))

indices = []
for label in [0, 1]:
    indices.extend(
        y[y == label].sample(
            n=per_class,
            random_state=42
        ).index
    )

X = X.loc[indices]
y = y.loc[indices]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

def create_model():
    return RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

# Model A: All 78 features
print("\nTraining model with all 78 features...", flush=True)

model_78 = create_model()
model_78.fit(X_train, y_train)

# Select top 34 using training data only
importance = pd.Series(
    model_78.feature_importances_,
    index=all_features
).sort_values(ascending=False)

selected_features = importance.head(34).index.tolist()

print("\nSelected 34 features:")
print(selected_features)

# Model B: Selected 34 features
print("\nTraining model with 34 features...", flush=True)

model_34 = create_model()
model_34.fit(X_train[selected_features], y_train)

def evaluate(name, model, test_data):
    predictions = model.predict(test_data)
    probabilities = model.predict_proba(test_data)[:, 1]

    print(f"\n===== {name} =====")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
    print("F1-score:", round(f1_score(y_test, predictions, zero_division=0), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["BENIGN", "DDoS"],
        zero_division=0
    ))

evaluate("MODEL A - 78 FEATURES", model_78, X_test)
evaluate("MODEL B - 34 FEATURES", model_34, X_test[selected_features])

# Save reduced model separately
joblib.dump(model_34, REDUCED_MODEL)

pd.Series(selected_features).to_csv(
    BASE_DIR / "selected_34_features.csv",
    index=False,
    header=["Feature"]
)

print("\nReduced model saved:", REDUCED_MODEL)
print("Selected features saved: selected_34_features.csv")

