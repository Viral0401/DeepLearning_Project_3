"""Check every saved prediction against an independent rerun."""

import sys
from pathlib import Path

import numpy as np

other = Path(sys.argv[1])
files = list(Path("results").glob("*.npz"))
assert len(files) == 96
for f in files:
    with np.load(f) as a, np.load(other / f.name) as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k], err_msg=f.name)
print("All 96 prediction archives match exactly.")
