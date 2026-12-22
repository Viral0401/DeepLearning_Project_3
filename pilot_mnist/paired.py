"""Compare schedules within seed. Use the seed, not each prediction, as a replicate."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def paired(root, seed, first, second):
    rows = []
    for method in (first, second):
        path = root / f"mnist_{seed}_{method}_100_4_cnn"
        record = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as archive:
            a = dict(archive)
        assert record["seed"] == seed and record["method"] == method
        assert sum(e[0] for e in record["curve"]) == 28000
        assert a["y"].shape == (10000,)
        for key in ("absent", "aligned", "random", "conflict"):
            np.testing.assert_allclose(record[key], 100 * (a[key] == a["y"]).mean())
        rows.append(a)
    left, right = rows
    y, cue = left["y"], left["wrong"]
    np.testing.assert_array_equal(y, right["y"])
    np.testing.assert_array_equal(cue, right["wrong"])
    np.testing.assert_array_equal(
        cue, (y + np.random.default_rng(71).integers(1, 10, len(y))) % 10
    )
    shared = (left["absent"] == y) & (right["absent"] == y)
    result = dict(seed=seed, comparison=second, shared=int(shared.sum()))
    for name, a in zip(("earlier", "later"), rows):
        result[name] = 100 * (a["conflict"] == y).mean()
        result[name + "_retained"] = 100 * (a["conflict"][shared] == y[shared]).mean()
        result[name + "_followed"] = 100 * (a["conflict"][shared] == cue[shared]).mean()
    result["difference"] = result["later"] - result["earlier"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="extra")
    folder = Path(parser.parse_args().folder)
    rows = []
    for root, seeds in [(Path("results"), [11, 22, 33]), (folder, range(44, 144, 11))]:
        for first, second in [("fade", "reverse"), ("early", "late")]:
            for seed in seeds:
                rows.append(dict(source=root.name, **paired(root, seed, first, second)))
    data = pd.DataFrame(rows)
    data.to_csv(folder / "paired.csv", index=False)
    print(data.groupby(["source", "comparison"]).mean().round(2).to_string())
    for name, group in data.groupby(["source", "comparison"]):
        delta = group.difference
        # Two-sided 95% Student t critical values, df=2 and df=9.
        radius = {3: 4.303, 10: 2.262}[len(delta)] * delta.sem()
        print(
            name,
            "mean, SD, lower, upper, wins",
            delta.mean(),
            delta.std(),
            delta.mean() - radius,
            delta.mean() + radius,
            (delta > 0).sum(),
        )


if __name__ == "__main__":
    main()
