
import pandas as pd
import joblib

MODEL_PATH = "ids_model_v2.pkl"
CSV_PATH = "live_test.csv"

model = joblib.load(MODEL_PATH)
live_df = pd.read_csv(CSV_PATH)

# CICFlowMeter time features: seconds to microseconds
TIME_FEATURES = [
    "flow_duration",
    "flow_iat_mean", "flow_iat_max", "flow_iat_min", "flow_iat_std",
    "fwd_iat_tot", "fwd_iat_mean", "fwd_iat_max", "fwd_iat_min", "fwd_iat_std",
    "bwd_iat_tot", "bwd_iat_mean", "bwd_iat_max", "bwd_iat_min", "bwd_iat_std",
    "active_max", "active_min", "active_mean", "active_std",
    "idle_max", "idle_min", "idle_mean", "idle_std"
]

live_df[TIME_FEATURES] = live_df[TIME_FEATURES] * 1_000_000

# Match model's exact feature order
mapping = {
    # We will insert your verified mapping here
}

print("Live rows:", len(live_df))
print("Model features:", len(model.feature_names_in_))
print("Time conversion applied.")
print("Next: connect and validate all 78 feature mappings.")
