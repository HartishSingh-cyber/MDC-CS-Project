
import joblib
import pandas as pd
import numpy as np

# ==========================================
# AI-IDS LIVE TRAFFIC ANALYSIS
# ==========================================

MODEL_FILE = "ids_model_v2.pkl"
CSV_FILE = "live_test.csv"

print("Loading AI model and live traffic...")

model = joblib.load(MODEL_FILE)
df = pd.read_csv(CSV_FILE)

# CICFlowMeter output name -> model feature name
mapping = {
    "dst_port": "Destination Port",
    "flow_duration": "Flow Duration",
    "tot_fwd_pkts": "Total Fwd Packets",
    "tot_bwd_pkts": "Total Backward Packets",
    "totlen_fwd_pkts": "Total Length of Fwd Packets",
    "totlen_bwd_pkts": "Total Length of Bwd Packets",
    "fwd_pkt_len_max": "Fwd Packet Length Max",
    "fwd_pkt_len_min": "Fwd Packet Length Min",
    "fwd_pkt_len_mean": "Fwd Packet Length Mean",
    "fwd_pkt_len_std": "Fwd Packet Length Std",
    "bwd_pkt_len_max": "Bwd Packet Length Max",
    "bwd_pkt_len_min": "Bwd Packet Length Min",
    "bwd_pkt_len_mean": "Bwd Packet Length Mean",
    "bwd_pkt_len_std": "Bwd Packet Length Std",
    "flow_byts_s": "Flow Bytes/s",
    "flow_pkts_s": "Flow Packets/s",
    "flow_iat_mean": "Flow IAT Mean",
    "flow_iat_std": "Flow IAT Std",
    "flow_iat_max": "Flow IAT Max",
    "flow_iat_min": "Flow IAT Min",
    "fwd_iat_tot": "Fwd IAT Total",
    "fwd_iat_mean": "Fwd IAT Mean",
    "fwd_iat_std": "Fwd IAT Std",
    "fwd_iat_max": "Fwd IAT Max",
    "fwd_iat_min": "Fwd IAT Min",
    "bwd_iat_tot": "Bwd IAT Total",
    "bwd_iat_mean": "Bwd IAT Mean",
    "bwd_iat_std": "Bwd IAT Std",
    "bwd_iat_max": "Bwd IAT Max",
    "bwd_iat_min": "Bwd IAT Min",
    "fwd_psh_flags": "Fwd PSH Flags",
    "bwd_psh_flags": "Bwd PSH Flags",
    "fwd_urg_flags": "Fwd URG Flags",
    "bwd_urg_flags": "Bwd URG Flags",
    "fwd_header_len": "Fwd Header Length",
    "bwd_header_len": "Bwd Header Length",
    "fwd_pkts_s": "Fwd Packets/s",
    "bwd_pkts_s": "Bwd Packets/s",
    "pkt_len_min": "Min Packet Length",
    "pkt_len_max": "Max Packet Length",
    "pkt_len_mean": "Packet Length Mean",
    "pkt_len_std": "Packet Length Std",
    "pkt_len_var": "Packet Length Variance",
    "fin_flag_cnt": "FIN Flag Count",
    "syn_flag_cnt": "SYN Flag Count",
    "rst_flag_cnt": "RST Flag Count",
    "psh_flag_cnt": "PSH Flag Count",
    "ack_flag_cnt": "ACK Flag Count",
    "urg_flag_cnt": "URG Flag Count",
    "cwr_flag_count": "CWE Flag Count",
    "ece_flag_cnt": "ECE Flag Count",
    "down_up_ratio": "Down/Up Ratio",
    "pkt_size_avg": "Average Packet Size",
    "fwd_seg_size_avg": "Avg Fwd Segment Size",
    "bwd_seg_size_avg": "Avg Bwd Segment Size",
    "fwd_byts_b_avg": "Fwd Avg Bytes/Bulk",
    "fwd_pkts_b_avg": "Fwd Avg Packets/Bulk",
    "fwd_blk_rate_avg": "Fwd Avg Bulk Rate",
    "bwd_byts_b_avg": "Bwd Avg Bytes/Bulk",
    "bwd_pkts_b_avg": "Bwd Avg Packets/Bulk",
    "bwd_blk_rate_avg": "Bwd Avg Bulk Rate",
    "subflow_fwd_pkts": "Subflow Fwd Packets",
    "subflow_bwd_pkts": "Subflow Bwd Packets",
    "subflow_fwd_byts": "Subflow Fwd Bytes",
    "subflow_bwd_byts": "Subflow Bwd Bytes",
    "init_fwd_win_byts": "Init_Win_bytes_forward",
    "init_bwd_win_byts": "Init_Win_bytes_backward",
    "fwd_act_data_pkts": "act_data_pkt_fwd",
    "fwd_seg_size_min": "min_seg_size_forward",
    "active_mean": "Active Mean",
    "active_std": "Active Std",
    "active_max": "Active Max",
    "active_min": "Active Min",
    "idle_mean": "Idle Mean",
    "idle_std": "Idle Std",
    "idle_max": "Idle Max",
    "idle_min": "Idle Min",
}

# ==========================================
# CONVERT TIME FEATURES TO MICROSECONDS
# ==========================================

TIME_FEATURES = [
    "flow_duration",
    "flow_iat_mean", "flow_iat_max", "flow_iat_min", "flow_iat_std",
    "fwd_iat_tot", "fwd_iat_mean", "fwd_iat_max", "fwd_iat_min", "fwd_iat_std",
    "bwd_iat_tot", "bwd_iat_mean", "bwd_iat_max", "bwd_iat_min", "bwd_iat_std",
    "active_max", "active_min", "active_mean", "active_std",
    "idle_max", "idle_min", "idle_mean", "idle_std"
]

missing_time = [c for c in TIME_FEATURES if c not in df.columns]
if missing_time:
    raise ValueError(f"Missing time columns: {missing_time}")

df[TIME_FEATURES] = df[TIME_FEATURES].apply(
    pd.to_numeric, errors="coerce"
) * 1_000_000

# ==========================================
# VALIDATE AND BUILD MODEL INPUT
# ==========================================

expected = list(model.feature_names_in_)

missing_features = [
    feature for feature in expected
    if feature not in mapping.values()
    and feature != "Fwd Header Length.1"
]

if missing_features:
    raise ValueError(f"Unmapped model features: {missing_features}")

missing_sources = [
    source for source in mapping
    if source not in df.columns
]

if missing_sources:
    raise ValueError(f"Missing live CSV columns: {missing_sources}")

reverse_mapping = {
    model_feature: live_column
    for live_column, model_feature in mapping.items()
}

X = pd.DataFrame(index=df.index)

for feature in expected:
    if feature == "Fwd Header Length.1":
        X[feature] = df["fwd_header_len"]
    else:
        X[feature] = df[reverse_mapping[feature]]

X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

if X.shape[1] != 78 or list(X.columns) != expected:
    raise ValueError("Model feature validation failed!")

print("\nFeature validation: 78/78")
print("Running AI predictions...\n")

# ==========================================
# AI PREDICTIONS
# ==========================================

predictions = model.predict(X)
probabilities = model.predict_proba(X)

ddos_index = list(model.classes_).index(1)

for i, prediction in enumerate(predictions[:20]):
    label = "DDoS" if prediction == 1 else "BENIGN"
    probability = probabilities[i, ddos_index]

    print(
        f"Flow {i+1}: {label} | "
        f"DDoS probability: {probability:.2%}"
    )

print("\n========== SUMMARY ==========")
print("Total flows:", len(X))
print("DDoS predictions:", int((predictions == 1).sum()))
print("BENIGN predictions:", int((predictions == 0).sum()))
print("=============================")

# ==========================================
# TOP 10 HIGH-RATE FLOW ANALYSIS
# ==========================================

print("\n===== TOP 10 HIGH-RATE FLOWS =====")

top_indices = df["flow_pkts_s"].nlargest(10).index

for i in top_indices:
    label = "DDoS" if predictions[i] == 1 else "BENIGN"
    probability = probabilities[i, ddos_index]

    print(
        f"Source: {df.loc[i, 'src_ip']} | "
        f"Destination: {df.loc[i, 'dst_ip']} | "
        f"Packets/sec: {df.loc[i, 'flow_pkts_s']:.2f} | "
        f"Prediction: {label} | "
        f"DDoS probability: {probability:.2%}"
    )

print("\n===== ANALYSIS COMPLETE =====")
