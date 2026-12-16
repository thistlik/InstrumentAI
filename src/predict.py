from pathlib import Path
import argparse
import librosa
import numpy as np
import torch
from model import InstrumentCNN

SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
DURATION = 10
WINDOW_SAMPLES = SAMPLE_RATE * DURATION
WINDOW_HOP_SECONDS = 5

CLASSES = [
    "accordion", "banjo", "bass", "cello", "clarinet",
    "cymbals", "drums", "flute", "guitar", "mallet_percussion",
    "mandolin", "organ", "piano", "saxophone", "synthesizer",
    "trombone", "trumpet", "ukulele", "violin", "voice",
]

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "model" / "best_model.pth"


def audio_window_to_mel(audio_window):
    mel = librosa.feature.melspectrogram(
        y=audio_window, sr=SAMPLE_RATE, n_fft=N_FFT,
        hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = np.maximum(mel_db, -80.0) / 80.0
    return mel_db.astype(np.float32)


def split_audio_into_windows(audio):
    if len(audio) <= WINDOW_SAMPLES:
        padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        padded[:len(audio)] = audio
        return [padded]

    hop_samples = int(WINDOW_HOP_SECONDS * SAMPLE_RATE)
    windows = []
    for start in range(0, len(audio), hop_samples):
        segment = audio[start:start + WINDOW_SAMPLES]
        if len(segment) == 0:
            continue
        if len(segment) < WINDOW_SAMPLES:
            padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
            padded[:len(segment)] = segment
            segment = padded
        windows.append(segment)
        if start + WINDOW_SAMPLES >= len(audio):
            break
    return windows

class InstrumentPredictor:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Не знайдено ваги моделі: {model_path}. "
                "Скопіюй best_model.pth у папку model/."
            )

        self.model = InstrumentCNN(num_classes=len(CLASSES)).to(self.device)
        state = torch.load(
            model_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state)
        self.model.eval()
        print(f"Модель завантажена: {model_path}")
        print(f"Пристрій: {self.device}")

    def predict(self, audio_path, threshold=0.5):
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Не знайдено аудіофайл: {audio_path}")

        audio, _ = librosa.load(
            str(audio_path), sr=SAMPLE_RATE, mono=True
        )
        if audio.size == 0:
            raise ValueError("Аудіофайл порожній або не вдалося прочитати аудіо.")

        windows = split_audio_into_windows(audio)
        mel_arrays = [audio_window_to_mel(window) for window in windows]
        batch = np.stack(mel_arrays)[:, np.newaxis, :, :]
        batch_tensor = torch.from_numpy(batch).to(self.device)

        with torch.inference_mode():
            logits = self.model(batch_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy()

        scores = probabilities.max(axis=0)
        results = [
            {
                "instrument": name,
                "score": float(score),
                "detected": bool(score >= threshold),
            }
            for name, score in zip(CLASSES, scores)
        ]
        results.sort(key=lambda item: item["score"], reverse=True)

        return {
            "audio_path": str(audio_path),
            "duration_seconds": len(audio) / SAMPLE_RATE,
            "windows_analyzed": len(windows),
            "threshold": threshold,
            "results": results,
            "detected_instruments": [
                item for item in results if item["detected"]
            ],
        }


def main():
    parser = argparse.ArgumentParser(
        description="Розпізнавання музичних інструментів InstrumentAI."
    )
    parser.add_argument("audio", help="Шлях до аудіофайлу")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold має бути в діапазоні від 0 до 1")

    predictor = InstrumentPredictor(model_path=args.model)
    output = predictor.predict(args.audio, threshold=args.threshold)

    print("\n========== INSTRUMENTAI RESULTS ==========")
    print(f"Тривалість: {output['duration_seconds']:.1f} сек.")
    print(f"Проаналізовано фрагментів: {output['windows_analyzed']}")
    print(f"Поріг: {output['threshold']:.2f}")
    print("\nІнструменти за рівнем оцінки:")
    for item in output["results"]:
        status = "DETECTED" if item["detected"] else "-"
        print(
            f"{item['instrument']:22s} "
            f"{item['score'] * 100:6.2f}%  {status}"
        )

    if output["detected_instruments"]:
        names = ", ".join(
            item["instrument"] for item in output["detected_instruments"]
        )
        print("\nРозпізнані інструменти:", names)
    else:
        print("\nІнструментів вище заданого порогу не знайдено.")
    print("==========================================")


if __name__ == "__main__":
    main()
