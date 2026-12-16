import pandas as pd
import json
from pathlib import Path

DATASET_PATH = Path("dataset/openmic-2018")

labels = pd.read_csv(
    DATASET_PATH / "openmic-2018-aggregated-labels.csv"
)

metadata = pd.read_csv(
    DATASET_PATH / "openmic-2018-metadata.csv"
)

with open(DATASET_PATH / "class-map.json", "r") as file:
    class_map = json.load(file)

print("===== DATASET INFORMATION =====")

print("\nКількість записів у файлі міток:")
print(len(labels))

print("\nКолонки файлу міток:")
print(labels.columns.tolist())

print("\nПерші 10 рядків міток:")
print(labels.head(10))

print("\nКолонки метаданих:")
print(metadata.columns.tolist())

print("\nПерші 5 рядків метаданих:")
print(metadata.head())

print("\n===== INSTRUMENT CLASSES =====")

print(class_map)

print("\n===== AUDIO FILES =====")

audio_path = DATASET_PATH / "audio"

audio_files = list(audio_path.rglob("*.ogg"))

print("Кількість аудіофайлів:", len(audio_files))

if audio_files:
    print("\nПриклад аудіофайлів:")
    for file in audio_files[:5]:
        print(file)
