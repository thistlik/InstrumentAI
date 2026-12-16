
from pathlib import Path
import numpy as np

from preprocessing import InstrumentDataset, DATASET_PATH, audio_to_mel


CACHE_PATH = DATASET_PATH.parent / "processed" / "train"
CACHE_PATH.mkdir(parents=True, exist_ok=True)

dataset = InstrumentDataset("train")

total = len(dataset.sample_keys)

print(f"Записів для обробки: {total}")
print(f"Папка кешу: {CACHE_PATH}")

for i, sample_key in enumerate(dataset.sample_keys, start=1):

    output_path = CACHE_PATH / f"{sample_key}.npy"

    if output_path.exists():
        continue

    audio_path = (
        DATASET_PATH
        / "audio"
        / sample_key[:3]
        / f"{sample_key}.ogg"
    )

    if not audio_path.exists():
        print(f"Не знайдено: {audio_path}")
        continue

    mel = audio_to_mel(audio_path)

    np.save(output_path, mel.astype(np.float16))

    if i % 500 == 0:
        print(f"Оброблено: {i}/{total}")

print("\nКешування завершено!")
