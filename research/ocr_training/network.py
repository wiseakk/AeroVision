"""Компактный свёрточный OCR с CTC и сменным блоком последовательности."""

import torch
from torch import nn

from .encoding import ALPHABET


ARCHITECTURES = ("temporal", "gru")


class CompactOCR(nn.Module):
    def __init__(self, architecture: str):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Неизвестный вариант OCR: {architecture}")
        layers = []
        incoming = 1
        for channels, stride in ((24, (2, 2)), (40, (2, 2)), (64, (2, 1)), (96, (2, 1))):
            layers.extend((nn.Conv2d(incoming, channels, 3, stride=stride, padding=1, bias=False),
                           nn.BatchNorm2d(channels), nn.ReLU(inplace=True)))
            incoming = channels
        self.backbone = nn.Sequential(*layers)
        self.architecture = architecture
        if architecture == "gru":
            self.sequence = nn.GRU(96, 64, batch_first=True, bidirectional=True)
            self.classifier = nn.Linear(128, len(ALPHABET))
        else:
            self.sequence = nn.Sequential(nn.Conv1d(96, 96, 3, padding=1), nn.ReLU(inplace=True),
                                          nn.Conv1d(96, 96, 3, dilation=2, padding=2), nn.ReLU(inplace=True))
            self.classifier = nn.Linear(96, len(ALPHABET))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        columns = self.backbone(image).mean(dim=2)
        if self.architecture == "gru":
            features, _ = self.sequence(columns.transpose(1, 2))
        else:
            features = (columns + self.sequence(columns)).transpose(1, 2)
        return self.classifier(features)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
