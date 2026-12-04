import pandas as pd
import numpy as np
import joblib
import os

MODEL_FILE = "ids_model_34_features.pkl"
TRAIN_FILE = os.path.join(
    "MachineLearningCVE",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)
LIVE_FILE = "live_test.csv"

print("\n========== AI-IDS FEATURE COMPATIBILITY CHECK ==========\n")

# 1. Load model and files
model = joblib.load(MODEL_FILE)
features = list(model.feature_names_in_)

print("Loading training dataset...")
train = pd.read_csv(TRAIN_FILE, nrows=200000, low_memory=False)
train.columns = train.columns.str.strip()

print("Loading live traffic...")
live = pd.read_csv(LIVE_FILE)
live.columns = live.columns.str.strip()

print("Training rows:", len(train))
print("Live flows:", len(live))
print("Model features:", len(features))

# 2. CICFlowMeter column mapping
mapping = {
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "act_data_pkt_fwd": "fwd_act_data_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",
    "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Fwd Header Length.1": "fwd_header_len",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Total": "fwd_iat_tot",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Destination Port": "dst_port",
    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Fwd IAT Max": "fwd_iat_max",
    "Total Length of Bwd Packets": "totlen_bwd_pkts",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Average Packet Size": "pkt_size_avg",
    "Bwd Packets/s": "bwd_pkts_s",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",
    "Bwd IAT Max": "bwd_iat_max",
    "Flow IAT Std": "flow_iat_std",
    "Max Packet Length": "pkt_len_max",
    "Bwd IAT Total": "bwd_iat_tot"
}

# 3. Check columns
missing_train = [f for f in features if f not in train.columns]
missing_live = [
    f for f in features
    if mapping.get(f) not in live.columns
]

if missing_train:
    print("\nMissing training columns:", missing_train)
    raise ValueError("Training dataset feature mismatch!")

if missing_live:
    print("\nMissing live columns:", missing_live)
    raise ValueError("Live traffic feature mismatch!")

# 4. Prepare training data
train["Label"] = train["Label"].astype(str).str.strip()
benign = train[train["Label"].str.upper() == "BENIGN"].copy()

if benign.empty:
    raise ValueError("No BENIGN rows found in training dataset!")

train_data = benign[features].apply(pd.to_numeric, errors="coerce")
train_data = train_data.replace([np.inf, -np.inf], np.nan).dropna()

# 5. Prepare live data in exact model feature order
live_data = pd.DataFrame(index=live.index)

for feature in features:
    live_column = mapping[feature]
    live_data[feature] = pd.to_numeric(
        live[live_column], errors="coerce"
    )

# CICFlowMeter time values are seconds; CIC-IDS uses microseconds
time_features = [
    "Fwd IAT Std",
    "Fwd IAT Total",
    "Fwd IAT Max",
    "Fwd IAT Mean",
    "Bwd IAT Max",
    "Flow IAT Std",
    "Bwd IAT Total"
]

for feature in time_features:
    if feature in live_data.columns:
        live_data[feature] = live_data[feature] * 1_000_000

live_data = live_data.replace([np.inf, -np.inf], np.nan)

print("\n========== FEATURE COMPARISON ==========")

results = []

for feature in features:
    t = train_data[feature].dropna()
    l = live_data[feature].dropna()

    if len(t) == 0 or len(l) == 0:
        continue

    results.append({
        "Feature": feature,
        "Train Median": t.median(),
        "Live Median": l.median(),
        "Train 95%": t.quantile(0.95),
        "Live 95%": l.quantile(0.95),
        "Train Zero %": (t == 0).mean() * 100,
        "Live Zero %": (l == 0).mean() * 100
    })

report = pd.DataFrame(results)
print(report.to_string(index=False))

report.to_csv("feature_compatibility_report.csv", index=False)

print("\n========== DATA QUALITY ==========")
print("Training usable rows:", len(train_data))
print("Live total rows:", len(live_data))
print("Live rows with missing values:", live_data.isna().any(axis=1).sum())
print("Live duplicate rows:", live.duplicated().sum())

print("\nReport saved: feature_compatibility_report.csv")
print("\n========== CHECK COMPLETED ==========")