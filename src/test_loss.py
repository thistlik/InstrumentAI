
import torch

from losses import MaskedBCELoss


predictions = torch.tensor([
    [1.0, -1.0, 0.5, 0.2]
], requires_grad=True)

targets = torch.tensor([
    [0.8, 0.0, 0.4, 0.0]
])

mask = torch.tensor([
    [1.0, 1.0, 1.0, 0.0]
])

criterion = MaskedBCELoss()

loss = criterion(predictions, targets, mask)

print("Loss:", loss.item())

loss.backward()

print("Градієнти:", predictions.grad)

print("Перевірка завершена!")
