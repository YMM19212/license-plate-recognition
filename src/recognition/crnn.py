"""CRNN model for license plate OCR."""

from __future__ import annotations

import torch
from torch import nn


class BidirectionalLSTM(nn.Module):
    """BiLSTM followed by a linear projection."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int) -> None:
        super().__init__()
        self.rnn = nn.LSTM(n_in, n_hidden, bidirectional=True)
        self.embedding = nn.Linear(n_hidden * 2, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recurrent, _ = self.rnn(x)
        t, b, h = recurrent.size()
        out = self.embedding(recurrent.reshape(t * b, h))
        return out.view(t, b, -1)


class CRNN(nn.Module):
    """CRNN baseline.

    Input shape: B x 3 x 48 x W
    Output shape: T x B x C, suitable for torch.nn.CTCLoss
    """

    def __init__(self, num_classes: int, img_height: int = 48, hidden_size: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        if img_height != 48:
            raise ValueError("This baseline expects img_height=48. Adjust CNN pooling before changing it.")
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (3, 3), (1, 1), (0, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, hidden_size, hidden_size),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            BidirectionalLSTM(hidden_size, hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)
        if features.size(2) != 1:
            raise RuntimeError(f"Expected CNN height 1, got {features.shape}")
        features = features.squeeze(2).permute(2, 0, 1)
        return self.rnn(features)
