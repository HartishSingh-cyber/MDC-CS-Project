
from scapy.all import sniff, IP, TCP, UDP, ICMP
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import time

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent
FLOW_FILE = BASE_DIR / "network_flows.csv"

IDLE_TIMEOUT = 30
ACTIVE_TIMEOUT = 120

packet_count = 0
protocols = Counter()
flows = {}

# ---------------- FLOW IDENTIFICATION ----------------

def get_flow_key(packet):
    ip = packet[IP]

    if TCP in packet:
        protocol = "TCP"
        src_port = packet[TCP].sport
        dst_port = packet[TCP].dport

    elif UDP in packet:
        protocol = "UDP"
        src_port = packet[UDP].sport
        dst_port = packet[UDP].dport

    elif ICMP in packet:
        protocol = "ICMP"
        src_port = 0
        dst_port = 0

    else:
        return None

    forward = (ip.src, src_port, ip.dst, dst_port, protocol)
    backward = (ip.dst, dst_port, ip.src, src_port, protocol)

    return min(forward, backward), forward


# ---------------- SAVE FLOW ----------------

def save_flow(key, flow):
    duration = max(flow["last_time"] - flow["start_time"], 0)

    row = {
        "Timestamp": datetime.fromtimestamp(
            flow["start_time"]
        ).strftime("%Y-%m-%d %H:%M:%S"),

        "Source IP": flow["src"],
        "Destination IP": flow["dst"],
        "Source Port": flow["src_port"],
        "Destination Port": flow["dst_port"],
        "Protocol": flow["protocol"],
        "Flow Duration": round(duration, 6),
        "Total Packets": flow["fwd_packets"] + flow["bwd_packets"],
        "Forward Packets": flow["fwd_packets"],
        "Backward Packets": flow["bwd_packets"],
        "Forward Bytes": flow["fwd_bytes"],
        "Backward Bytes": flow["bwd_bytes"],
        "Total Bytes": flow["fwd_bytes"] + flow["bwd_bytes"],
        "Average Packet Size": round(
            sum(flow["lengths"]) / len(flow["lengths"]), 2
        ),
        "SYN Flags": flow["syn"],
        "ACK Flags": flow["ack"],
        "FIN Flags": flow["fin"],
        "RST Flags": flow["rst"]
    }

    file_exists = FLOW_FILE.exists()

    with open(FLOW_FILE, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    print(
        f"FLOW SAVED | {flow['src']} -> {flow['dst']} | "
        f"Packets: {row['Total Packets']} | "
        f"Bytes: {row['Total Bytes']}"
    )


# ---------------- PROCESS PACKETS ----------------

def process_packet(packet):
    global packet_count

    if IP not in packet:
        return

    result = get_flow_key(packet)

    if result is None:
        return

    key, direction = result

    ip = packet[IP]
    timestamp = float(packet.time)
    size = len(packet)

    protocol = direction[4]

    packet_count += 1
    protocols[protocol] += 1

    if key not in flows:
        flows[key] = {
            "src": direction[0],
            "dst": direction[2],
            "src_port": direction[1],
            "dst_port": direction[3],
            "protocol": protocol,
            "start_time": timestamp,
            "last_time": timestamp,
            "fwd_packets": 0,
            "bwd_packets": 0,
            "fwd_bytes": 0,
            "bwd_bytes": 0,
            "lengths": [],
            "syn": 0,
            "ack": 0,
            "fin": 0,
            "rst": 0
        }

    flow = flows[key]

    is_forward = (
        ip.src == flow["src"]
        and ip.dst == flow["dst"]
    )

    if is_forward:
        flow["fwd_packets"] += 1
        flow["fwd_bytes"] += size
    else:
        flow["bwd_packets"] += 1
        flow["bwd_bytes"] += size

    flow["lengths"].append(size)
    flow["last_time"] = timestamp

    if TCP in packet:
        flags = packet[TCP].flags
        flow["syn"] += int(bool(flags & 0x02))
        flow["ack"] += int(bool(flags & 0x10))
        flow["fin"] += int(bool(flags & 0x01))
        flow["rst"] += int(bool(flags & 0x04))

    print(
        f"{datetime.now().strftime('%H:%M:%S')} | "
        f"Packet #{packet_count} | {protocol} | "
        f"{ip.src} -> {ip.dst} | {size} bytes"
    )

    # Flush expired flows
    for flow_key, old_flow in list(flows.items()):
        idle_time = timestamp - old_flow["last_time"]
        active_time = timestamp - old_flow["start_time"]

        if idle_time >= IDLE_TIMEOUT or active_time >= ACTIVE_TIMEOUT:
            save_flow(flow_key, old_flow)
            del flows[flow_key]


# ---------------- START CAPTURE ----------------

print("=" * 50)
print("       AI-IDS LIVE NETWORK MONITOR")
print("=" * 50)
print("Capturing TCP, UDP and ICMP traffic.")
print("Press CTRL+C to stop.")
print("Flow timeout:", IDLE_TIMEOUT, "seconds")

try:
    sniff(
        prn=process_packet,
        store=False
    )

except KeyboardInterrupt:
    print("\nStopping packet capture...")

finally:
    for key, flow in list(flows.items()):
        save_flow(key, flow)

    print("\nTotal packets:", packet_count)
    print("Protocol statistics:", dict(protocols))
    print("Flow records saved to:", FLOW_FILE)
