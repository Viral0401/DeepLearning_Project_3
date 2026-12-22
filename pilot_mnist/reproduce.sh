#!/usr/bin/env bash
# Run from the repository root in an activated Python 3.12 environment.
set -euo pipefail
export OUT="${OUT:-replication}"
python - <<'PY'
import sys, os, platform
from pathlib import Path
from importlib.metadata import version
assert sys.version_info[:2] == (3, 12), "Please use Python 3.12."
for line in Path("requirements.txt").read_text().splitlines():
    name, expected = line.split("==")
    actual = version(name)
    if actual.split("+")[0] != expected:
        sys.exit(f"{name}: expected {expected}, found {actual}")
print(platform.platform(), sys.version, version("torch"), os.environ.get("DEVICE","cpu"))
out = Path(os.environ["OUT"]).resolve()
if out in [Path(d).resolve() for d in ("results","extra","rerun",".")]:
    sys.exit("Use a separate output directory for replication.")
out.mkdir(parents=True, exist_ok=True)
PY
python -m unittest -v
python audit.py
for seed in 11 22 33; do
  python run.py mnist "$seed"
  python run.py fashion "$seed"
  python residual.py "$seed"
done
python analyze.py
python audit.py "$OUT"
python compare.py "$OUT"
OUT="$OUT/extra" python extension.py 44 55 66 77 88 99 110 121 132 143
python paired.py "$OUT/extra"
python hue.py "$OUT/extra"
