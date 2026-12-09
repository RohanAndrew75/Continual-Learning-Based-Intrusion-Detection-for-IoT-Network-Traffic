
import numpy as np
import pandas as pd
from pathlib import Path

# Update this path to the actual saved synthetic dataset.
DATA_PATH = Path("outputs/stage19_synthetic_demo/20261123_015645/synthetic_top30_dataset.npz")

data = np.load(DATA_PATH)

feature_names = data["feature_columns"]

print("\nTop30 Feature Mapping:")
for i, name in enumerate(feature_names):
    print(f"{i:02d}: {name}")
    
X = data["X_synth"]
y = data["y_conditioning"]

class_names = {
    12: "XSS",
    15: "Ransomware",
    16: "Shellcode",
    17: "Analysis",
}

print("Dataset shape:", X.shape)

for class_id, name in class_names.items():
    samples = X[y == class_id]

    if len(samples) == 0:
        print(f"\n{name}: No samples found")
        continue

    unique_count = len(np.unique(samples, axis=0))
    duplicate_pct = (
        1 - unique_count / len(samples)
    ) * 100

    feature_std = samples.std(axis=0)

    print(f"\n{'=' * 45}")
    print(name)
    print("Samples:", len(samples))
    print("Unique rows:", unique_count)
    print(f"Duplicate percentage: {duplicate_pct:.2f}%")
    print(f"Average feature std: {feature_std.mean():.6f}")
    print(f"Minimum feature std: {feature_std.min():.6f}")
    print(f"Maximum feature std: {feature_std.max():.6f}")
    print(f"Feature range: {samples.min():.4f} to {samples.max():.4f}")

    stats = pd.DataFrame({
        "mean": samples.mean(axis=0),
        "std": samples.std(axis=0),
        "min": samples.min(axis=0),
        "max": samples.max(axis=0),
    })

    print("\nFeature statistics:")
    print(stats.to_string())
