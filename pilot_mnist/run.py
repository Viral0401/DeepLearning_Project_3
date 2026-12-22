"""Paired shortcut experiments. Run from the repository root."""

import colorsys
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(1)
device = os.getenv("DEVICE", "cpu")
out = Path(os.getenv("OUT", "results"))
out.mkdir(exist_ok=True)
palette = torch.tensor(
    [colorsys.hsv_to_rgb(i / 10, 1, 1) for i in range(10)], device=device
)
seeds = [11, 22, 33]
N = 8000


def load(d):
    """Verify IDX files and return the fixed train, validation and test tensors."""
    urls = dict(
        mnist="https://storage.googleapis.com/cvdf-datasets/mnist/",
        fashion="https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    )
    checks = {
        path: md
        for md, path in map(str.split, Path("checksums.txt").read_text().splitlines())
    }

    def read(name, offset):
        path = Path("data") / (d + "-" + name + "-ubyte.gz")
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urllib.request.urlretrieve(urls[d] + name + "-ubyte.gz", path)
        assert hashlib.md5(path.read_bytes()).hexdigest() == checks[str(path)]
        return torch.from_numpy(
            np.frombuffer(
                gzip.decompress(path.read_bytes()), np.uint8, offset=offset
            ).copy()
        )

    def part(prefix, idx):
        x = read(prefix + "-images-idx3", 16).reshape(-1, 1, 28, 28)[idx].float() / 255
        x = F.pad(F.avg_pool2d(x, 2), (0, 4)).expand(-1, 3, -1, -1).contiguous()
        return x.to(device), read(prefix + "-labels-idx1", 8)[idx].long().to(device)

    idx = np.random.default_rng(2026).permutation(60000)
    return (
        part("train", idx[:N]),
        part("train", idx[N : N + 1000]),
        part("t10k", slice(None)),
    )


def stamp(x, c, s):
    """Copy the batch and place a side-s patch indexed by c in the margin."""
    z = x.clone()
    z[:, :, :s, -s:] = palette[c, :, None, None]
    return z


def model(arch):
    """Build an untrained MLP or convolutional classifier for 3 x 14 x 18 inputs."""
    if arch == "mlp":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(756, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(192, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


def exposures(method):
    """Number of visible patches in each of seven epochs, rounded per epoch."""
    down = np.rint(np.linspace(N, 0, 7)).astype(int)
    if method in ("early", "late"):
        first = np.linspace(N, 0, 6, dtype=int)
        return list(first if method == "early" else first[::-1]) + [N // 2]
    return dict(
        always=[N] * 7, clean=[0] * 7, fixed=[N // 2] * 7, fade=down, reverse=down[::-1]
    )[method]


def run(d, data, seed, method="always", p=100, s=4, arch="cnn"):
    """Fit one condition. p is percent agreement and s is the patch side in pixels."""
    name = f"{d}_{seed}_{method}_{p}_{s}_{arch}"
    path = out / (name + ".json")
    if path.exists():
        return
    start = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model(arch).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    (x, y), (vx, vy), (tx, ty) = data
    # Assign each example a persistent patch identity, independent of order.
    c = y.clone()
    bad = rng.permutation(N)[N * p // 100 :]
    c[bad] = (
        y[bad] + torch.as_tensor(rng.integers(1, 10, len(bad)), device=device)
    ) % 10
    patched = stamp(x, c, s)
    curves = []

    @torch.no_grad()
    def probs(z):
        return torch.cat([net(b).softmax(1) for b in z.split(256)])

    def acc(a, b):
        return 100 * (a == b).double().mean().item()

    for count in exposures(method):
        # Draw every rank even at zero exposure to keep paired batch orders identical.
        shown = rng.permutation(N)[:count]
        z = x.clone()
        z[shown] = patched[shown]
        losses = []
        for j in rng.permutation(N).reshape(-1, 200):
            loss = F.cross_entropy(net(z[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        curves.append(
            [
                int(count),
                torch.stack(losses).mean().item(),
                acc(probs(vx).argmax(1), vy),
                acc(probs(stamp(vx, (vy + 1) % 10, s)).argmax(1), vy),
            ]
        )
    g = np.random.default_rng(71)
    wrong = (ty + torch.as_tensor(g.integers(1, 10, len(ty)), device=device)) % 10
    random = torch.as_tensor(g.integers(0, 10, len(ty)), device=device)
    record = dict(
        dataset=d, seed=seed, method=method, p=p, size=s, arch=arch, curve=curves
    )
    saved = {"y": ty, "wrong": wrong}
    for key, col in [
        ("absent", None),
        ("aligned", ty),
        ("random", random),
        ("conflict", wrong),
    ]:
        conf, pred = probs(tx if col is None else stamp(tx, col, s)).max(1)
        saved[key] = pred
        record[key] = acc(pred, ty)
    saved["confidence"] = conf
    record.update(
        follow=acc(pred, wrong),
        flip=100 - acc(pred, saved["absent"]),
        seconds=time.time() - start,
    )
    np.savez_compressed(
        out / (name + ".npz"), **{k: v.cpu().numpy() for k, v in saved.items()}
    )
    path.write_text(json.dumps(record))
    print(name, round(record["seconds"], 1), round(record["conflict"], 2), flush=True)


if __name__ == "__main__":
    d, seed = sys.argv[1:3]
    data = load(d)
    for method in ["always", "fixed", "fade", "reverse", "clean"]:
        run(d, data, int(seed), method)
    for method in ["early", "late"]:
        run(d, data, int(seed), method)
    if d == "mnist":
        for p in [10, 25, 50, 75, 90]:
            run(d, data, int(seed), p=p)
        for size in [1, 2, 3]:
            run(d, data, int(seed), s=size)
        for method in ["always", "fixed", "fade", "reverse", "clean"]:
            run(d, data, int(seed), method, arch="mlp")
