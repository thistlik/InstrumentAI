
import pandas as pd
from pathlib import Path

DATASET_PATH = Path("dataset/openmic-2018")

sample_key = "000046_3840"

responses = pd.read_csv(
    DATASET_PATH / "openmic-2018-individual-responses.csv"
)

print("===== CSV COLUMNS =====")
print(responses.columns.tolist())

print("\n===== INDIVIDUAL RESPONSES =====")

sample = responses[
    responses["sample_key"] == sample_key
]

print(sample.to_string(index=False))
