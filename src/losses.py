import torch
import torch.nn as nn


class MaskedBCELoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, predictions, targets, mask):

        loss = self.bce(predictions, targets)

        loss = loss * mask

        loss = loss.sum() / mask.sum().clamp(min=1.0)

        return loss
