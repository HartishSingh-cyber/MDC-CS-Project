
import os
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="AI-IDS | Security Dashboard",
    page_icon="🛡️",
    layout="wide"
)

MODEL_FILE = "ids_model_77_features.pkl"
CSV_FILE = "live_test.csv"
OUTPUT_FILE = "live_predictions_77.csv"

# ================= CUSTOM CSS =================
st.markdown("""
<style>
.stApp {
    background-color: #080e1a;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #101a2b;
}
h1, h2, h3 {
    color: #e8f4ff;
}
.metric-card {
    background: linear-gradient(135deg, #14243a, #101827);
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #203b55;
    margin-bottom: 10px;
}
.metric-title {
    color: #9aafc7;
    font-size: 14px;
}
.metric-value {
    color: #00e5ff;
    font-size: 30px;
    font-weight: bold;
}
.status-online {
    color: #00ff99;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ================= FEATURE MAPPING =================
# Model feature name -> CICFlowMeter column

FEATURE_MAP = {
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
    "Idle Min": "idle_min"
}

# Time measurements converted from seconds to microseconds.
TIME_FEATURES = [
    "flow_duration",
    "flow_iat_mean", "flow_iat_std",
    "flow_iat_max", "flow_iat_min",
    "fwd_iat_tot", "fwd_iat_mean",
    "fwd_iat_std", "fwd_iat_max", "fwd_iat_min",
    "bwd_iat_tot", "bwd_iat_mean",
    "bwd_iat_std", "bwd_iat_max", "bwd_iat_min",
    "active_mean", "active_std",
    "active_max", "active_min",
    "idle_mean", "idle_std",
    "idle_max", "idle_min"
]

# ================= LOAD MODEL =================
@st.cache_resource
def load_model(model_path, model_modified):
    return joblib.load(model_path)

# ================= ANALYZE TRAFFIC =================
@st.cache_data(show_spinner="Analysing network traffic...")
def analyze_traffic(csv_path, csv_modified, model_path, model_modified):

    model = load_model(model_path, model_modified)

    data = pd.read_csv(csv_path)
    data.columns = data.columns.astype(str).str.strip()

    missing = [
        col for col in set(FEATURE_MAP.values())
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing CICFlowMeter columns: {missing}"
        )

    # Convert time features
    for col in TIME_FEATURES:
        data[col] = (
            pd.to_numeric(data[col], errors="coerce")
            * 1_000_000
        )

    expected = list(model.feature_names_in_)

    if len(expected) != 77:
        raise ValueError(
            f"Expected 77 model features, found {len(expected)}"
        )

    X = pd.DataFrame(index=data.index)

    # Match exact model feature order
    for feature in expected:

        if feature not in FEATURE_MAP:
            raise ValueError(
                f"Unmapped model feature: {feature}"
            )

        source = FEATURE_MAP[feature]

        X[feature] = pd.to_numeric(
            data[source],
            errors="coerce"
        )

    # Do not silently replace invalid measurements
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(
            f"Invalid or missing measurements in: {bad}"
        )

    if list(X.columns) != expected:
        raise ValueError("Model feature order mismatch!")

    # Predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("DDoS class 1 not found in model!")

    ddos_index = classes.index(1)

    data["Prediction"] = np.where(
        predictions == 1,
        "DDoS",
        "BENIGN"
    )

    data["DDoS Probability"] = (
        probabilities[:, ddos_index] * 100
    )

    # Protocol
    data["Protocol"] = (
        pd.to_numeric(data["protocol"], errors="coerce")
        .map({1: "ICMP", 6: "TCP", 17: "UDP"})
        .fillna(data["protocol"].astype(str))
    )

    # Timestamp
    data["Timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    # Save predictions
    data.to_csv(OUTPUT_FILE, index=False)

    return data

# ================= SIDEBAR =================
st.sidebar.title("🛡️ AI-IDS")
st.sidebar.caption("AI Intrusion Detection System")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Live Monitoring",
        "Attack Detection",
        "Packet Logs",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### SYSTEM STATUS")

if os.path.exists(MODEL_FILE) and os.path.exists(CSV_FILE):

    st.sidebar.markdown(
        '<p class="status-online">● Model and CSV available</p>',
        unsafe_allow_html=True
    )

    st.sidebar.caption("Random Forest | 77 Features")

else:
    st.sidebar.error("Model or CSV file missing!")

if st.sidebar.button("🔄 Refresh Traffic"):
    st.cache_data.clear()
    st.rerun()

# ================= RUN ANALYSIS =================
st.title("🛡️ AI Intrusion Detection System")
st.caption(
    "Network Security Dashboard | Random Forest AI"
)

if not os.path.exists(MODEL_FILE):
    st.error(f"Model not found: {MODEL_FILE}")
    st.stop()

if not os.path.exists(CSV_FILE):
    st.error(f"Traffic file not found: {CSV_FILE}")
    st.info("Generate live_test.csv using CICFlowMeter.")
    st.stop()

try:

    model_modified = os.path.getmtime(MODEL_FILE)
    csv_modified = os.path.getmtime(CSV_FILE)

    df = analyze_traffic(
        CSV_FILE,
        csv_modified,
        MODEL_FILE,
        model_modified
    )

except Exception as error:

    st.error(f"AI analysis failed: {error}")

    st.warning(
        "No predictions were generated. "
        "Check feature mapping and input measurements."
    )

    st.stop()

# ================= METRICS =================
total_flows = len(df)

attacks = int(
    (df["Prediction"] == "DDoS").sum()
)

benign = int(
    (df["Prediction"] == "BENIGN").sum()
)

avg_probability = (
    df["DDoS Probability"].mean()
    if total_flows else 0
)

capture_time = datetime.fromtimestamp(
    csv_modified
).strftime("%d %B %Y | %H:%M:%S")

# ================= DASHBOARD =================
if page == "Dashboard":

    st.markdown("### NETWORK OVERVIEW")

    st.caption(
        f"Capture: {CSV_FILE} | Updated: {capture_time}"
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("TOTAL FLOWS", total_flows, "#00e5ff"),
        ("BENIGN FLOWS", benign, "#00ff99"),
        ("DDoS DETECTED", attacks, "#ff4b6e"),
        ("AVG DDoS PROBABILITY",
         f"{avg_probability:.2f}%", "#ffaa33")
    ]

    for col, (label, value, color) in zip(
        [c1, c2, c3, c4], metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{label}</div>
                <div class="metric-value" style="color:{color}">
                    {value}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### NETWORK ANALYTICS")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Protocol Distribution")

        protocol_data = (
            df["Protocol"]
            .value_counts()
            .reset_index()
        )

        protocol_data.columns = [
            "Protocol", "Count"
        ]

        fig = px.pie(
            protocol_data,
            names="Protocol",
            values="Count",
            hole=0.65
        )

        fig.update_layout(
            paper_bgcolor="#101a2b",
            plot_bgcolor="#101a2b",
            font_color="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Traffic Overview")

        traffic = df.dropna(
            subset=["Timestamp"]
        ).copy()

        if not traffic.empty:

            traffic_data = (
                traffic.set_index("Timestamp")
                .resample("1min")
                .size()
                .reset_index(name="Flows")
            )

            fig = px.area(
                traffic_data,
                x="Timestamp",
                y="Flows"
            )

            fig.update_layout(
                paper_bgcolor="#101a2b",
                plot_bgcolor="#101a2b",
                font_color="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No valid timestamps available.")

    st.markdown("### RECENT NETWORK ACTIVITY")

    display_columns = [
        "Timestamp", "src_ip", "dst_ip",
        "src_port", "dst_port", "Protocol",
        "Prediction", "DDoS Probability"
    ]

    display_columns = [
        c for c in display_columns if c in df.columns
    ]

    st.dataframe(
        df[display_columns].tail(50).iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

# ================= MONITORING =================
elif page == "Live Monitoring":

    st.title("📡 Network Monitoring")

    st.info(
        "Showing predictions from the latest saved "
        "CICFlowMeter CSV capture. This is batch analysis, "
        "not continuous packet sniffing."
    )

    st.metric(
        "Analyzed Network Flows",
        total_flows
    )

    st.caption(f"Capture updated: {capture_time}")

    columns = [
        "Timestamp", "src_ip", "dst_ip",
        "Protocol", "Prediction", "DDoS Probability"
    ]

    columns = [
        c for c in columns if c in df.columns
    ]

    st.dataframe(
        df[columns].tail(100).iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

# ================= ATTACK DETECTION =================
elif page == "Attack Detection":

    st.title("🚨 Attack Detection Center")

    suspicious = df[
        df["Prediction"] == "DDoS"
    ].copy()

    st.metric(
        "DDoS Predictions",
        len(suspicious)
    )

    if not suspicious.empty:

        st.error(
            "The model classified these flows as DDoS."
        )

        columns = [
            "Timestamp", "src_ip", "dst_ip",
            "Protocol", "DDoS Probability"
        ]

        columns = [
            c for c in columns if c in suspicious.columns
        ]

        st.dataframe(
            suspicious[columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No DDoS predictions in the analyzed capture."
        )

    st.caption(
        "A BENIGN prediction does not prove that traffic is safe."
    )

# ================= PACKET LOGS =================
elif page == "Packet Logs":

    st.title("📋 Network Traffic Logs")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download AI Traffic Logs",
        df.to_csv(index=False).encode("utf-8"),
        "ai_ids_traffic_logs_77.csv",
        "text/csv"
    )

# ================= ABOUT PROJECT =================
elif page == "About Project":

    st.title("About AI-IDS")

    st.write("""
    AI-Based Intrusion Detection System analyses
    network flow measurements using a trained
    Random Forest machine-learning model.

    **Technologies Used:**
    - Python
    - Streamlit
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest Classifier
    - CIC-IDS2017 Dataset
    - CICFlowMeter

    **Model Classes:**
    - BENIGN (0)
    - DDoS (1)

    **Model Input:** 77 network traffic features.

    CWE Flag Count has been excluded because its
    live feature mapping was not verified.

    Selected time measurements are converted from
    seconds to microseconds to match the assumed
    training feature units.
    """)

    st.warning(
        "This is an experimental system. Training holdout "
        "accuracy does not guarantee real-world performance. "
        "Live feature compatibility requires independent validation."
    )

    st.info(
        "Developed as a BTech MDC Cybersecurity Project."
    )

# ================= FOOTER =================
st.markdown("---")

st.caption(
    "AI-IDS Prototype | Predictions are decision support, "
    "not proof of an attack or proof that traffic is safe."
)
