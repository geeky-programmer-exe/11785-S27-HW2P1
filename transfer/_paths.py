# Do not modify. Makes mytorch/, mytorch/nn/, models/ and transfer/ importable
# no matter which directory you run the scripts from.
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("mytorch", os.path.join("mytorch", "nn"), "models", "transfer"):
    full = os.path.join(ROOT, p)
    if full not in sys.path:
        sys.path.append(full)

DATA_PATH = os.path.join(ROOT, "data", "har.npz")
RESULTS_PATH = os.path.join(ROOT, "results.json")
