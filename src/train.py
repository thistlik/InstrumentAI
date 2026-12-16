import torch
from torch.utils.data import DataLoader, random_split

from preprocessing import InstrumentDataset
from model import InstrumentCNN
from losses import MaskedBCELoss

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Пристрій:", DEVICE)


dataset = InstrumentDataset("train")

train_size = int(len(dataset) * 0.85)
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


model = InstrumentCNN(num_classes=20).to(DEVICE)
criterion = MaskedBCELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def validate():
    model.eval()

    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for mel, labels, mask in val_loader:

            mel = mel.to(DEVICE)
            labels = labels.to(DEVICE)
            mask = mask.to(DEVICE)

            predictions = model(mel)
            loss = criterion(predictions, labels, mask)

            total_loss += loss.item()
            total_batches += 1

    model.train()

    return total_loss / total_batches


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0
    total_batches = 0

    for mel, labels, mask in train_loader:

        mel = mel.to(DEVICE)
        labels = labels.to(DEVICE)
        mask = mask.to(DEVICE)
        optimizer.zero_grad()
        predictions = model(mel)
        loss = criterion(predictions, labels, mask)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_batches += 1

    train_loss = total_loss / total_batches
    val_loss = validate()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )


torch.save(model.state_dict(), "instrument_cnn.pth")

print("\nНавчання завершено!")
print("Модель збережена у instrument_cnn.pth")
