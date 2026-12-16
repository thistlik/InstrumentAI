import json
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DATASET_PATH = Path("dataset/openmic-2018")
SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
DURATION = 10
TARGET_SAMPLES = SAMPLE_RATE * DURATION
TARGET_FRAMES = 1 + TARGET_SAMPLES // HOP_LENGTH

def load_classes():
    with open(DATASET_PATH / "class-map.json", "r", encoding="utf-8") as file:
        class_map = json.load(file)
    if isinstance(class_map, dict):
        if all(isinstance(v, int) for v in class_map.values()):
            classes = sorted(class_map.keys(), key=lambda name: class_map[name])
        elif all(isinstance(k, int) for k in class_map.keys()):
            classes = [name for name, index in sorted(class_map.items(), key=lambda item: item[0])]
        else:
            raise ValueError("Невідомий формат class-map.json")
    else:
        raise ValueError("class-map.json повинен містити словник")
    if len(classes) != 20:
        raise ValueError(f"Очікувалося 20 класів, отримано {len(classes)}")
    return classes

def load_labels():
    classes = load_classes()
    df = pd.read_csv(DATASET_PATH / "openmic-2018-aggregated-labels.csv")
    required = {"sample_key", "instrument", "relevance"}
    if not required.issubset(df.columns):
        raise ValueError("У CSV відсутні необхідні стовпці")
    pivot = df.pivot_table(index="sample_key", columns="instrument", values="relevance", aggfunc="mean").reindex(columns=classes)
    mask_df = pivot.notna().astype(np.float32)
    labels_df = pivot.fillna(0.0).astype(np.float32)
    return labels_df, mask_df, classes

def load_partition(partition_name):
    if partition_name not in ("train", "test"):
        raise ValueError("partition_name має бути train або test")
    filename = "split01_train.csv" if partition_name == "train" else "split01_test.csv"
    df = pd.read_csv(DATASET_PATH / "partitions" / filename)
    keys = df["sample_key"] if "sample_key" in df.columns else df.iloc[:, 0]
    return keys.astype(str).tolist()

def audio_to_mel(audio_path):
    audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    if len(audio) > TARGET_SAMPLES:
        audio = audio[:TARGET_SAMPLES]
    elif len(audio) < TARGET_SAMPLES:
        audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)))
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = np.maximum(mel_db, -80.0) / 80.0
    return mel_db.astype(np.float32)

class InstrumentDataset(Dataset):
    """Попередньо завантажує готові .npy у RAM та готує labels/masks одним масивом."""
    def __init__(self, partition_name, preload=True):
        self.labels_df, self.mask_df, self.classes = load_labels()
        keys = load_partition(partition_name)
        self.sample_keys = [key for key in keys if key in self.labels_df.index]
        self.cache_path = DATASET_PATH.parent / "processed" / partition_name
        if not self.sample_keys:
            raise RuntimeError(f"Немає доступних записів для {partition_name}")

        self.labels = self.labels_df.loc[self.sample_keys].to_numpy(dtype=np.float32, copy=True)
        self.masks = self.mask_df.loc[self.sample_keys].to_numpy(dtype=np.float32, copy=True)
        self.mels = None
        print(f"{partition_name}: {len(self.sample_keys)} записів")

        if preload:
            arrays = []
            for i, key in enumerate(self.sample_keys, 1):
                path = self.cache_path / f"{key}.npy"
                if not path.exists():
                    raise FileNotFoundError(f"Не знайдено спектрограму: {path}")
                mel = np.load(path, allow_pickle=False)
                if mel.dtype != np.float32:
                    mel = mel.astype(np.float32)
                if mel.ndim == 2:
                    mel = mel[None, :, :]
                if mel.ndim != 3 or mel.shape[0] != 1:
                    raise ValueError(f"Неправильна форма {path}: {mel.shape}")
                arrays.append(mel)
                if i % 2000 == 0:
                    print(f"Завантажено {i}/{len(self.sample_keys)} спектрограм")
            shapes = {a.shape for a in arrays}
            if len(shapes) != 1:
                raise ValueError(f"Спектрограми мають різні розміри: {shapes}")
            self.mels = np.stack(arrays).astype(np.float32, copy=False)
            print(f"Спектрограми у RAM: {self.mels.nbytes / (1024**3):.2f} GB")

    def __len__(self):
        return len(self.sample_keys)

    def __getitem__(self, index):
        if self.mels is not None:
            mel = torch.from_numpy(self.mels[index])
        else:
            path = self.cache_path / f"{self.sample_keys[index]}.npy"
            arr = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            mel = torch.from_numpy(arr)
        return mel, torch.from_numpy(self.labels[index]), torch.from_numpy(self.masks[index])
