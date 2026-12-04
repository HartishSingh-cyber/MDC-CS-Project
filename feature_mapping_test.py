
import joblib
import pandas as pd
import numpy as np

MODEL_FILE = "ids_model_77_features.pkl"
LIVE_FILE = "live_test.csv"
OUTPUT_FILE = "live_predictions_77.csv"

print("Loading 77-feature model and live traffic...")

model = joblib.load(MODEL_FILE)
df = pd.read_csv(LIVE_FILE)

mapping = {
    "Destination Port": "dst_port",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Total Length of Bwd Packets": "totlen_bwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Std": "flow_iat_std",
    "Flow IAT Max": "flow_iat_max",
    "Flow IAT Min": "flow_iat_min",
    "Fwd IAT Total": "fwd_iat_tot",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Max": "fwd_iat_max",
    "Fwd IAT Min": "fwd_iat_min",
    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max",
    "Bwd IAT Min": "bwd_iat_min",
    "Fwd PSH Flags": "fwd_psh_flags",
    "Bwd PSH Flags": "bwd_psh_flags",
    "Fwd URG Flags": "fwd_urg_flags",
    "Bwd URG Flags": "bwd_urg_flags",
    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",
    "Fwd Packets/s": "fwd_pkts_s",
    "Bwd Packets/s": "bwd_pkts_s",
    "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var",
    "FIN Flag Count": "fin_flag_cnt",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "ECE Flag Count": "ece_flag_cnt",
    "Down/Up Ratio": "down_up_ratio",
    "Average Packet Size": "pkt_size_avg",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",
    "Fwd Header Length.1": "fwd_header_len",
    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg",
    "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",
    "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",
    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",
    "act_data_pkt_fwd": "fwd_act_data_pkts",
    "min_seg_size_forward": "fwd_seg_size_min",
    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Active Max": "active_max",
    "Active Min": "active_min",
    "Idle Mean": "idle_mean",
    "Idle Std": "idle_std",
    "Idle Max": "idle_max",
    "Idle Min": "idle_min",
}

features = list(model.feature_names_in_)

# Verify every model feature has a mapping
unmapped = [f for f in features if f not in mapping]
if unmapped:
    raise ValueError(f"Unmapped model features: {unmapped}")

missing = [
    mapping[f] for f in features
    if mapping[f] not in df.columns
]
if missing:
    raise ValueError(f"Missing live CSV columns: {missing}")

# Create input in exact model training order
X = pd.DataFrame(index=df.index)

for feature in features:
    X[feature] = pd.to_numeric(
        df[mapping[feature]], errors="coerce"
    )

# CICFlowMeter time values: seconds -> microseconds
time_features = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std",
    "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean",
    "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min"
]

for feature in time_features:
    if feature in X.columns:
        X[feature] *= 1_000_000

# Do not silently replace invalid values
X = X.replace([np.inf, -np.inf], np.nan)

if X.isna().any().any():
    print("\nInvalid values by feature:")
    print(X.isna().sum()[X.isna().sum() > 0])
    raise ValueError("Fix invalid values before prediction.")

if len(features) != 77:
    raise ValueError(f"Expected 77 features, got {len(features)}")

print("\nModel features:", len(features))
print("Live flows:", len(X))
print("Running predictions...")

predictions = model.predict(X)
probabilities = model.predict_proba(X)

ddos_index = list(model.classes_).index(1)

result = df.copy()
result["Prediction"] = [
    "DDoS" if p == 1 else "BENIGN"
    for p in predictions
]
result["DDoS_Probability_Percent"] = (
    probabilities[:, ddos_index] * 100
).round(2)

result.to_csv(OUTPUT_FILE, index=False)

print("\nPrediction summary:")
print(result["Prediction"].value_counts())

print("\nTop 10 flows by DDoS probability:")
print(
    result.nlargest(10, "DDoS_Probability_Percent")[
        ["src_ip", "dst_ip", "protocol",
         "Prediction", "DDoS_Probability_Percent"]
    ].to_string(index=False)
)

print("\nSUCCESS! Results saved to:", OUTPUT_FILE)
