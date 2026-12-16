import pandas as pd
from pathlib import Path

DATASET_PATH = Path("dataset/openmic-2018")

labels = pd.read_csv(
    DATASET_PATH / "openmic-2018-aggregated-labels.csv"
)

print("===== GENERAL STATISTICS =====")

print("Унікальних аудіозаписів:", labels["sample_key"].nunique())
print("Усього анотацій:", len(labels))
print("Кількість класів:", labels["instrument"].nunique())

positive = (labels["relevance"] == 1.0).sum()
negative = (labels["relevance"] == 0.0).sum()
uncertain = (
    (labels["relevance"] > 0.0) &
    (labels["relevance"] < 1.0)
).sum()

print("\n===== RELEVANCE DISTRIBUTION =====")
print("Однозначно позитивні:", positive)
print("Однозначно негативні:", negative)
print("Проміжні оцінки:", uncertain)

print("\n===== STATISTICS BY INSTRUMENT =====")

stats = labels.groupby("instrument").agg(
    total=("relevance", "count"),
    positive=("relevance", lambda x: (x == 1.0).sum()),
    negative=("relevance", lambda x: (x == 0.0).sum()),
    uncertain=("relevance", lambda x: (
        (x > 0.0) & (x < 1.0)
    ).sum()),
    average_relevance=("relevance", "mean")
)

print(stats.to_string())

PARTITIONS_PATH = Path("dataset/openmic-2018/partitions")

train = pd.read_csv(PARTITIONS_PATH / "split01_train.csv")
test = pd.read_csv(PARTITIONS_PATH / "split01_test.csv")

print("===== TRAIN SET =====")
print("Кількість записів:", len(train))
print("Колонки:", train.columns.tolist())
print(train.head())

print("\n===== TEST SET =====")
print("Кількість записів:", len(test))
print("Колонки:", test.columns.tolist())
print(test.head())

train_ids = set(train.iloc[:, 0])
test_ids = set(test.iloc[:, 0])

print("\n===== CHECK =====")
print("Перетин Train і Test:", len(train_ids & test_ids))
print("Train унікальних ID:", len(train_ids))
print("Test унікальних ID:", len(test_ids))

sample_key = labels.iloc[0]["sample_key"]

audio_file = (
    DATASET_PATH / "audio" /
    str(sample_key)[:3] /
    f"{sample_key}.ogg"
)

print("\n===== AUDIO CHECK =====")
print("Sample key:", sample_key)
print("Audio path:", audio_file)
print("Файл існує:", audio_file.exists())
