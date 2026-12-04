
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

MODEL_FILE = "ids_model_v2.pkl"
DATA_FILE = "MachineLearningCVE/Friday-WorkingHours-Afternoon-DDoS.pcap_ISCX.csv"

print("Loading model and CIC-IDS2017 dataset...")

model = joblib.load(MODEL_FILE)
df = pd.read_csv(DATA_FILE)

df.columns = df.columns.str.strip()
df["Label"] = df["Label"].str.strip()

df = df[df["Label"].isin(["BENIGN", "DDoS"])].copy()

# Select a reproducible balanced test sample
benign = df[df["Label"] == "BENIGN"].sample(
    n=5000, random_state=123
)
ddos = df[df["Label"] == "DDoS"].sample(
    n=5000, random_state=123
)

test = pd.concat([benign, ddos]).sample(
    frac=1, random_state=123
)

expected = list(model.feature_names_in_)

X = test[expected].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

y_true = test["Label"].map({"BENIGN": 0, "DDoS": 1})

predictions = model.predict(X)

print("\n========== DDoS VALIDATION ==========")
print("Test samples:", len(test))
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, predictions))

print("\nClassification Report:")
print(classification_report(
    y_true,
    predictions,
    target_names=["BENIGN", "DDoS"]
))

print("DDoS detected:", int(((predictions == 1) & (y_true == 1)).sum()))
print("DDoS missed:", int(((predictions == 0) & (y_true == 1)).sum()))
print("False alarms:", int(((predictions == 1) & (y_true == 0)).sum()))
print("\n====================================")

