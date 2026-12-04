
import joblib
from pathlib import Path

model_path = Path(__file__).parent / "ids_model.pkl"

model = joblib.load(model_path)

print("===== AI MODEL INFORMATION =====")
print("Model type:", type(model).__name__)
print("Expected features:", model.n_features_in_)
print("Classes:", model.classes_)

if hasattr(model, "feature_names_in_"):
    print("\nFEATURE NAMES:")
    for i, name in enumerate(model.feature_names_in_, 1):
        print(i, name)

print("\nModel inspection completed.")
