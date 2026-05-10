"""LightPneumoNet — PyTorch port of Chauhan et al. 2025 (arXiv:2510.11232).

Architecture (verified from the paper):
  Block 1: Conv(16, 5x5, valid) x2 -> MaxPool(3x3)
  Block 2: Conv(32, 5x5, valid) x2 -> MaxPool(3x3)
  Block 3: Conv(64, 3x3, valid) x2 -> MaxPool(2x2)
  Block 4: Conv(128, 3x3, valid) x2 -> MaxPool(2x2)
  Head:    Flatten -> Linear(128, ReLU) -> Dropout(0.2) -> Linear(2)

Output is 2-class logits (softmax handled by CrossEntropyLoss during training,
applied explicitly only when interpreting predictions as probabilities).

Note: original paper uses 224x224 input; we use 224x224 because our EDA showed
the modal resolution is ~1000x700 and 224 discards too much diagnostic detail.
The architecture is fully convolutional up to flatten, so input size only
affects the flatten dim, which is computed dynamically.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int, kernel: int, pool: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=0),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=kernel, padding=0),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=pool),
    )


class LightPneumoNet(nn.Module):
    def __init__(self, input_size: int = 224, n_classes: int = 2, dropout: float = 0.2):
        super().__init__()

        self.features = nn.Sequential(
            _conv_block(in_ch=1, out_ch=16, kernel=5, pool=3),  # block 1
            _conv_block(in_ch=16, out_ch=32, kernel=5, pool=3),  # block 2
            _conv_block(in_ch=32, out_ch=64, kernel=3, pool=2),  # block 3
            _conv_block(in_ch=64, out_ch=128, kernel=3, pool=2),  # block 4
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_size, input_size)
            flat_dim = self.features(dummy).flatten(1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
