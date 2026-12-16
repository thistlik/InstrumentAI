
import torch

from torch.utils.data import DataLoader
from preprocessing import InstrumentDataset


dataset = InstrumentDataset("train")

print("\n===== DATASET TEST =====")

print("Кількість записів:", len(dataset))
print("Кількість класів:", len(dataset.classes))

print("\nКласи:")
for i, name in enumerate(dataset.classes):
    print(i, name)


mel, labels, mask = dataset[0]

print("\n===== FIRST SAMPLE =====")

print("Spectrogram shape:", mel.shape)
print("Labels shape:", labels.shape)
print("Mask shape:", mask.shape)

print("\nLabels:")
print(labels)

print("\nMask:")
print(mask)

print("\nВідомих міток:", int(mask.sum()))
print("Невідомих міток:", int((mask == 0).sum()))


loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)

mel_batch, labels_batch, mask_batch = next(iter(loader))

print("\n===== BATCH TEST =====")

print("Audio batch:", mel_batch.shape)
print("Labels batch:", labels_batch.shape)
print("Mask batch:", mask_batch.shape)

print("\nУсі перевірки пройдено!")
