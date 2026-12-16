
import pandas as pd
from pathlib import Path

DATASET_PATH = Path("dataset/openmic-2018")

sample_key = "000046_3840"

labels = pd.read_csv(
    DATASET_PATH / "openmic-2018-aggregated-labels.csv"
)

sample_labels = labels[
    labels["sample_key"] == sample_key
].copy()

sample_labels = sample_labels.sort_values(
    "relevance",
    ascending=False
)

print("===== AUDIO SAMPLE =====")
print("ID:", sample_key)

print("\n===== INSTRUMENT LABELS =====")

print(
    sample_labels[
        ["instrument", "relevance", "num_responses"]
    ].to_string(index=False)
)
