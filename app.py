
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI-IDS | Security Dashboard",
    page_icon="🛡️",
    layout="wide"
)

MODEL_FILE = "ids_model_v2.pkl"
CSV_FILE = "live_test.csv"

# ---------------- CUSTOM CSS ----------------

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
div[data-testid="stDataFrame"] {
    border: 1px solid #203b55;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- FEATURE MAPPING ----------------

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
    "idle_min": "Idle Min"
}

TIME_FEATURES = [
    "flow_duration",
    "flow_iat_mean", "flow_iat_max", "flow_iat_min", "flow_iat_std",
    "fwd_iat_tot", "fwd_iat_mean", "fwd_iat_max", "fwd_iat_min",
    "fwd_iat_std", "bwd_iat_tot", "bwd_iat_mean", "bwd_iat_max",
    "bwd_iat_min", "bwd_iat_std", "active_max", "active_min",
    "active_mean", "active_std", "idle_max", "idle_min",
    "idle_mean", "idle_std"
]

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

# ---------------- LOAD AND PREDICT ----------------

@st.cache_data
def analyze_traffic(file_modified):
    model = load_model()
    data = pd.read_csv(CSV_FILE)

    missing_sources = [c for c in mapping if c not in data.columns]
    missing_times = [c for c in TIME_FEATURES if c not in data.columns]

    if missing_sources or missing_times:
        raise ValueError(
            f"Missing source columns: {missing_sources}; "
            f"missing time columns: {missing_times}"
        )

    data[TIME_FEATURES] = data[TIME_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    ) * 1_000_000

    expected = list(model.feature_names_in_)
    reverse_mapping = {
        model_feature: live_column
        for live_column, model_feature in mapping.items()
    }

    X = pd.DataFrame(index=data.index)

    for feature in expected:
        if feature == "Fwd Header Length.1":
            X[feature] = data["fwd_header_len"]
        elif feature in reverse_mapping:
            X[feature] = data[reverse_mapping[feature]]
        else:
            raise ValueError(f"Unmapped model feature: {feature}")

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    if X.shape[1] != 78 or list(X.columns) != expected:
        raise ValueError("Model feature validation failed.")

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    ddos_index = list(model.classes_).index(1)

    data["Prediction"] = np.where(
        predictions == 1, "DDoS", "BENIGN"
    )
    data["DDoS Probability"] = probabilities[:, ddos_index] * 100

    data["Protocol"] = data["protocol"].map({
        1: "ICMP",
        6: "TCP",
        17: "UDP"
    }).fillna(data["protocol"].astype(str))

    data["Timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    return data

# ---------------- SIDEBAR ----------------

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
        '<p class="status-online">● Model and traffic file available</p>',
        unsafe_allow_html=True
    )
    st.sidebar.caption("AI Engine: Random Forest")
else:
    st.sidebar.error("Model or traffic CSV not found.")

if st.sidebar.button("🔄 Refresh Traffic"):
    st.cache_data.clear()
    st.rerun()

# ---------------- ANALYSIS ----------------

try:
    if not os.path.exists(MODEL_FILE):
        st.error(f"Model file not found: {MODEL_FILE}")
        st.stop()

    if not os.path.exists(CSV_FILE):
        st.error(f"Traffic file not found: {CSV_FILE}")
        st.info("Run CICFlowMeter capture to generate live_test.csv.")
        st.stop()

    file_modified = os.path.getmtime(CSV_FILE)
    df = analyze_traffic(file_modified)

except Exception as error:
    st.error(f"AI analysis failed: {error}")
    st.stop()

total_flows = len(df)
attacks = int((df["Prediction"] == "DDoS").sum())
benign = int((df["Prediction"] == "BENIGN").sum())
average_probability = (
    df["DDoS Probability"].mean() if total_flows else 0
)

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("🛡️ AI Intrusion Detection Dashboard")
    st.caption("Network Security Monitoring | Random Forest AI")

    st.markdown(
        f"Last Updated: {datetime.now().strftime('%d %B %Y | %H:%M:%S')}"
    )

    st.markdown("### NETWORK OVERVIEW")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("TOTAL FLOWS", total_flows, "#00e5ff"),
        ("BENIGN FLOWS", benign, "#00ff99"),
        ("DDoS DETECTED", attacks, "#ff4b6e"),
        ("AVG DDoS PROBABILITY", f"{average_probability:.2f}%", "#ffaa33")
    ]

    for col, (label, value, color) in zip([c1, c2, c3, c4], metrics):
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
        protocol_data = df["Protocol"].value_counts().reset_index()
        protocol_data.columns = ["Protocol", "Count"]

        fig = px.pie(
            protocol_data,
            names="Protocol",
            values="Count",
            hole=0.65,
            color_discrete_sequence=["#00d4ff", "#00ff99", "#ff4b6e"]
        )
        fig.update_layout(
            paper_bgcolor="#101a2b",
            plot_bgcolor="#101a2b",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Traffic Overview")
        traffic = df.dropna(subset=["Timestamp"]).copy()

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
                y="Flows",
                color_discrete_sequence=["#00d4ff"]
            )
            fig.update_layout(
                paper_bgcolor="#101a2b",
                plot_bgcolor="#101a2b",
                font_color="white"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No valid timestamps available.")

    st.markdown("### RECENT NETWORK ACTIVITY")
    display_columns = [
        "Timestamp", "src_ip", "dst_ip", "src_port",
        "dst_port", "Protocol", "Prediction", "DDoS Probability"
    ]
    st.dataframe(
        df[display_columns].tail(50).iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

# ---------------- LIVE MONITORING ----------------

elif page == "Live Monitoring":

    st.title("📡 Live Network Monitoring")
    st.info(
        "Showing AI predictions from the latest saved CICFlowMeter CSV. "
        "Use Refresh Traffic after generating a new capture."
    )

    st.metric("Analyzed Network Flows", total_flows)

    st.dataframe(
        df[[
            "Timestamp", "src_ip", "dst_ip",
            "Protocol", "Prediction", "DDoS Probability"
        ]].tail(100).iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

# ---------------- ATTACK DETECTION ----------------

elif page == "Attack Detection":

    st.title("🚨 Attack Detection Center")

    suspicious = df[df["Prediction"] == "DDoS"].copy()

    st.metric("DDoS Predictions", len(suspicious))

    if not suspicious.empty:
        st.error("AI model classified some flows as DDoS.")
        st.dataframe(
            suspicious[[
                "Timestamp", "src_ip", "dst_ip",
                "Protocol", "DDoS Probability"
            ]],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.success("No DDoS predictions in the analyzed CSV.")

# ---------------- PACKET LOGS ----------------

elif page == "Packet Logs":

    st.title("📋 Network Traffic Logs")

    st.dataframe(df, use_container_width=True, hide_index=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download AI Traffic Logs",
        csv,
        "ai_ids_traffic_logs.csv",
        "text/csv"
    )

# ---------------- ABOUT ----------------

elif page == "About Project":

    st.title("About AI-IDS")

    st.write("""
    AI-Based Intrusion Detection System monitors network flow data
    and classifies traffic using a trained Random Forest model.

    **Technologies Used:**
    - Python
    - Streamlit
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest Classifier
    - CIC-IDS2017 Dataset
    - CICFlowMeter

    **Model Classes:**
    - BENIGN
    - DDoS

    **Model Input:** 78 network traffic features.
    """)

    st.warning(
        "This is an experimental model. Live feature compatibility and "
        "real-world detection performance still require independent validation."
    )

    st.info("Developed as a BTech MDC Cybersecurity Project.")
