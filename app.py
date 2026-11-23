
import streamlit as st
import pandas as pd
import plotly.express as px
import random
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI-IDS | Security Dashboard",
    page_icon="🛡️",
    layout="wide"
)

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
st.sidebar.markdown(
    '<p class="status-online">● Dashboard Online</p>',
    unsafe_allow_html=True
)
st.sidebar.caption("AI Engine: Demo Mode")


# ---------------- DEMO DATA ----------------

if "packets" not in st.session_state:
    st.session_state.packets = [
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source IP": "192.168.1.10",
            "Destination IP": "192.168.1.1",
            "Protocol": "TCP",
            "Prediction": "BENIGN",
            "Size": 512
        },
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source IP": "192.168.1.20",
            "Destination IP": "192.168.1.1",
            "Protocol": "UDP",
            "Prediction": "DDoS",
            "Size": 1024
        },
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source IP": "192.168.1.15",
            "Destination IP": "192.168.1.1",
            "Protocol": "TCP",
            "Prediction": "BENIGN",
            "Size": 256
        }
    ]

df = pd.DataFrame(st.session_state.packets)

total_packets = len(df)
attacks = int((df["Prediction"] != "BENIGN").sum())
benign = total_packets - attacks
security_score = max(0, 100 - attacks * 10)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("🛡️ AI Intrusion Detection Dashboard")
    st.caption("Real-Time Network Security Monitoring")

    st.markdown(
        f"Last Updated: {datetime.now().strftime('%d %B %Y | %H:%M:%S')}"
    )

    st.markdown("### NETWORK OVERVIEW")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">TOTAL PACKETS</div>
        <div class="metric-value">{total_packets}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">BENIGN TRAFFIC</div>
        <div class="metric-value">{benign}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">THREATS DETECTED</div>
        <div class="metric-value" style="color:#ff4b6e">{attacks}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">SECURITY SCORE</div>
        <div class="metric-value" style="color:#00ff99">{security_score}%</div>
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

        traffic_data = pd.DataFrame({
            "Time": list(range(1, 11)),
            "Packets": [random.randint(10, 100) for _ in range(10)]
        })

        fig = px.area(
            traffic_data,
            x="Time",
            y="Packets",
            color_discrete_sequence=["#00d4ff"]
        )

        fig.update_layout(
            paper_bgcolor="#101a2b",
            plot_bgcolor="#101a2b",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### RECENT NETWORK ACTIVITY")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# ---------------- LIVE MONITORING ----------------

elif page == "Live Monitoring":

    st.title("📡 Live Network Monitoring")

    st.success("Dashboard is running in demo mode.")

    if st.button("Generate Demo Packet"):
        new_packet = {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source IP": "192.168.1." + str(random.randint(2, 254)),
            "Destination IP": "192.168.1.1",
            "Protocol": random.choice(["TCP", "UDP", "ICMP"]),
            "Prediction": random.choice(["BENIGN", "BENIGN", "DDoS"]),
            "Size": random.randint(64, 1500)
        }

        st.session_state.packets.append(new_packet)
        st.rerun()

    df = pd.DataFrame(st.session_state.packets)
    st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------- ATTACK DETECTION ----------------

elif page == "Attack Detection":

    st.title("🚨 Attack Detection Center")

    df = pd.DataFrame(st.session_state.packets)

    suspicious = df[df["Prediction"] != "BENIGN"]

    st.metric("Total Suspicious Packets", len(suspicious))

    if len(suspicious) > 0:
        st.error("Suspicious network activity detected!")
        st.dataframe(suspicious, use_container_width=True)
    else:
        st.success("No attacks detected in the available packet data.")


# ---------------- PACKET LOGS ----------------

elif page == "Packet Logs":

    st.title("📋 Network Packet Logs")

    df = pd.DataFrame(st.session_state.packets)

    st.dataframe(df, use_container_width=True, hide_index=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Packet Logs",
        csv,
        "ai_ids_packet_logs.csv",
        "text/csv"
    )


# ---------------- ABOUT ----------------

elif page == "About Project":

    st.title("About AI-IDS")

    st.write("""
    AI-Based Intrusion Detection System is a cybersecurity project
    designed to monitor network traffic and identify suspicious
    activities using Machine Learning.

    **Technologies Used:**

    - Python
    - Streamlit
    - Scikit-learn
    - Random Forest Classifier
    - CIC-IDS Dataset
    - Scapy

    **Machine Learning Model:**

    Random Forest is used to classify network traffic
    into benign and malicious categories.
    """)

    st.info("Developed as a BTech MDC Cybersecurity Project.")
