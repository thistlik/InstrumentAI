import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

DATASET_PATH = Path("dataset/openmic-2018")

sample_key = "000046_3840"

audio_path = (
    DATASET_PATH / "audio" /
    sample_key[:3] /
    f"{sample_key}.ogg"
)

if not audio_path.exists():
    raise FileNotFoundError(f"Audio not found: {audio_path}")

audio, sr = librosa.load(
    audio_path,
    sr=22050
)

duration = len(audio) / sr

print("Sample:", sample_key)
print("Sample rate:", sr)
print("Duration:", round(duration, 2), "seconds")
print("Audio shape:", audio.shape)

mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft=2048,
    hop_length=512,
    n_mels=128
)

mel_db = librosa.power_to_db(
    mel,
    ref=np.max
)

print("Spectrogram shape:", mel_db.shape)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

librosa.display.waveshow(
    audio,
    sr=sr,
    ax=axes[0]
)

axes[0].set_title("Audio Waveform")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")

img = librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=512,
    x_axis="time",
    y_axis="mel",
    ax=axes[1]
)

axes[1].set_title("Mel Spectrogram")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Frequency (Mel)")

fig.colorbar(
    img,
    ax=axes[1],
    format="%+2.0f dB"
)

plt.tight_layout()
plt.show()
