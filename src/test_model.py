
import torch

from model import InstrumentCNN

model = InstrumentCNN()

x = torch.randn(4, 1, 128, 431)

output = model(x)

print("Вхідний розмір:", x.shape)
print("Вихідний розмір:", output.shape)

scores = torch.sigmoid(output)

print("Оцінки інструментів:")
print(scores[0])

print("\nКількість виходів:", output.shape[1])
