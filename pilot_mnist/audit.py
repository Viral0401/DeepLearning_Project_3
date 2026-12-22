"""Audit the archived study offline without PyTorch or dataset downloads."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
runs = pd.read_csv(root / "runs.csv")
keys = ["dataset", "arch", "p", "size", "method"]
metrics = ["aligned", "absent", "random", "conflict", "follow", "flip", "lost"]
assert len(runs) == 96
assert len(list(root.glob("*.npz"))) == len(list(root.glob("*.json"))) == 96
expected = {
    "always": [8000] * 7,
    "clean": [0] * 7,
    "fixed": [4000] * 7,
    "fade": [8000, 6667, 5333, 4000, 2667, 1333, 0],
    "early": [8000, 6400, 4800, 3200, 1600, 0, 4000],
}
expected["reverse"] = expected["fade"][::-1]
expected["late"] = expected["early"][:6][::-1] + [4000]
assert runs.groupby(keys).seed.apply(lambda x: sorted(x) == [11, 22, 33]).all()
labels = {}
for row in runs.to_dict("records"):
    stem = "{dataset}_{seed}_{method}_{p}_{size}_{arch}".format(**row)
    record = json.loads((root / (stem + ".json")).read_text())
    for key in keys + ["seed"]:
        assert record[key] == row[key], stem
    counts = [epoch[0] for epoch in record["curve"]]
    total = {"always": 56000, "clean": 0}.get(row["method"], 28000)
    assert counts == expected[row["method"]] and sum(counts) == total, stem
    with np.load(root / (stem + ".npz")) as data:
        y, wrong, pred, absent = (data[k] for k in ("y", "wrong", "conflict", "absent"))
        assert y.shape == (10000,)
        np.testing.assert_array_equal(labels.setdefault(row["dataset"], y), y)
        offsets = np.random.default_rng(71).integers(1, 10, len(y))
        np.testing.assert_array_equal(wrong, (y + offsets) % 10)
        events = {k: data[k] == y for k in metrics[:4]}
        events.update(
            follow=pred == wrong,
            flip=pred != absent,
            lost=(absent == y) & (pred == wrong),
        )
        for key, event in events.items():
            value = 100 * event.mean()
            np.testing.assert_allclose(value, row[key], err_msg=stem + key)
            if key != "lost":
                np.testing.assert_allclose(value, record[key], err_msg=stem + key)
summary = pd.read_csv(root / "summary.csv", header=[0, 1], index_col=list(range(5)))
pd.testing.assert_frame_equal(summary, runs.groupby(keys)[metrics].agg(["mean", "std"]))
print("Verified 96 runs, seven metrics per run and all grouped means and SDs.")
