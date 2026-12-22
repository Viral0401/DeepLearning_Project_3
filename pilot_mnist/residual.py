"""Capacity check on the same inputs with two residual blocks."""

import sys

from torch import nn

import run as r


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(12, 12, 3, padding=1), nn.ReLU(), nn.Conv2d(12, 12, 3, padding=1)
        )

    def forward(self, x):
        return (x + self.branch(x)).relu()


def residual(arch):
    assert arch == "res"
    return nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        Block(),
        nn.MaxPool2d(2),
        Block(),
        nn.Flatten(),
        nn.Linear(144, 10),
    )


if __name__ == "__main__":
    data = r.load("mnist")
    r.model = residual
    for method in ["always", "fixed", "fade", "reverse", "clean"]:
        r.run("mnist", data, int(sys.argv[1]), method, arch="res")
