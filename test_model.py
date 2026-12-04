
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "ids_model.pkl")

csv_file = (
    BASE_DIR
    / "MachineLearningCVE"
    / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)

print("Loading dataset...")
df = pd.read_csv(csv_file, low_memory=False)
df.columns = df.columns.str.strip()

df["Label"] = df["Label"].str.strip()

# Select both classes
benign = df[df["Label"] == "BENIGN"].sample(
    n=10, random_state=42
)

ddos = df[df["Label"] == "DDoS"].sample(
    n=10, random_state=42
)

test = pd.concat([benign, ddos])

features = list(model.feature_names_in_)

X = test[features].replace(
    [float("inf"), float("-inf")], float("nan")
)

valid = X.notna().all(axis=1)

X = X.loc[valid]
y = test.loc[valid, "Label"]

predictions = model.predict(X)

predicted_labels = [
    "DDoS" if p == 1 else "BENIGN"
    for p in predictions
]

print("\n===== BENIGN AND DDOS TEST =====")

for actual, predicted in zip(y, predicted_labels):
    print(f"Actual: {actual} | Predicted: {predicted}")

print("\nConfusion Matrix:")
print(confusion_matrix(y, predicted_labels,
                       labels=["BENIGN", "DDoS"]))

print("\nClassification Report:")
print(classification_report(y, predicted_labels,
                            zero_division=0))
