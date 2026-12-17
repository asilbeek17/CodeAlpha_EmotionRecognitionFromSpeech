"""The three networks compared in this project.

All take (batch, 3, n_mfcc, frames) and return one logit per emotion.
"""
import torch
from torch import nn

from .config import EMOTIONS, N_MFCC


def conv_block(in_ch, out_ch, pool):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool),
    )


class CNN(nn.Module):
    """Treats the MFCC matrix as a small three-channel image."""

    def __init__(self, n_classes=len(EMOTIONS)):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, 2),
            conv_block(32, 64, 2),
            conv_block(64, 96, 2),
            conv_block(96, 128, 2),
        )
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=2)                                   # pool frequency
        x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], 1)  # pool time
        return self.head(x)


class AttentionPool(nn.Module):
    """Weighted average over time, with the weights learned. Emotion is often
    carried by a few stressed syllables, not by every frame equally."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, x):                       # (batch, time, dim)
        weights = self.score(x).softmax(dim=1)
        return (weights * x).sum(dim=1)


class LSTMNet(nn.Module):
    """Bidirectional LSTM that reads the MFCC frames in order."""

    def __init__(self, n_classes=len(EMOTIONS), hidden=96):
        super().__init__()
        self.lstm = nn.LSTM(3 * N_MFCC, hidden, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.pool = AttentionPool(2 * hidden)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).flatten(2)        # (batch, frames, 3 * n_mfcc)
        x = x[:, ::2]                               # every other frame is plenty
        x, _ = self.lstm(x)
        return self.head(self.pool(x))


class CRNN(nn.Module):
    """Convolutions find local patterns, the LSTM follows how they change."""

    def __init__(self, n_classes=len(EMOTIONS), hidden=96):
        super().__init__()
        self.conv = nn.Sequential(
            conv_block(3, 32, (2, 2)),
            conv_block(32, 64, (2, 2)),
            conv_block(64, 96, (2, 1)),
        )
        self.lstm = nn.LSTM(96 * (N_MFCC // 8), hidden, batch_first=True,
                            bidirectional=True)
        self.pool = AttentionPool(2 * hidden)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        x = self.conv(x)                            # (batch, ch, coef, time)
        x = x.permute(0, 3, 1, 2).flatten(2)        # (batch, time, ch * coef)
        x, _ = self.lstm(x)
        return self.head(self.pool(x))


MODELS = {"cnn": CNN, "lstm": LSTMNet, "cnn_lstm": CRNN}


def build(name):
    return MODELS[name]()
