"""
Data loading and splitting for Part 3. Do not modify.

Dataset: UCI Human Activity Recognition Using Smartphones.
  X       : (10299, 9, 128) float32  - 9 inertial channels, 2.56 s windows at 50 Hz
  y       : (10299,) int64          - activity 0..5
  subject : (10299,) int64          - volunteer 1..30
Windows overlap by 50%, so neighbouring windows share data. All splits below are
made in time order with a gap, never by random shuffling, so test windows never
overlap training windows.
"""
import hashlib
import numpy as np

import _paths

ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
NUM_CLASSES = 6
NUM_SUBJECTS = 30
BUDGETS = [1, 10, "all"]   # labelled target windows per class
NUM_REPEATS = 3               # independent label draws per budget
GAP = 2                       # windows dropped between consecutive splits


def load_har(path=None):
    d = np.load(path or _paths.DATA_PATH)
    return {"X": d["X"].astype(np.float32), "y": d["y"].astype(np.int64),
            "subject": d["subject"].astype(np.int64)}


def _hash_int(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def target_subject_for(andrew_id):
    """Your personal held-out subject (1..30)."""
    andrew_id = andrew_id.strip().lower()
    if not andrew_id:
        raise ValueError("Set ANDREW_ID in transfer/config.py")
    return _hash_int("hw2p1-transfer-target:" + andrew_id) % NUM_SUBJECTS + 1


def seed_for(andrew_id):
    return _hash_int("hw2p1-transfer-seed:" + andrew_id.strip().lower()) % (2 ** 31)


def _time_split(idx, first_fraction, gap):
    """Split an index array (already in time order) into [first | gap | rest]."""
    n_first = int(round(len(idx) * first_fraction))
    return idx[:n_first], idx[n_first + gap:]


def make_split(data, target_subject):
    """
    source_train / source_val : all other subjects, per (subject, class) the first 90% / last 10%
    target_pool               : target subject, per class the first 50% (you may draw labels from here)
    target_test               : target subject, per class the remaining windows after a gap
    Inputs are normalized per channel with the source_train mean/std.
    """
    X, y, s = data["X"], data["y"], data["subject"]
    parts = {k: [] for k in ("source_train", "source_val", "target_pool", "target_test")}
    for subj in np.unique(s):
        for c in range(NUM_CLASSES):
            idx = np.where((s == subj) & (y == c))[0]   # file order == time order
            if len(idx) == 0:
                continue
            if subj == target_subject:
                a, b = _time_split(idx, 0.5, GAP)
                parts["target_pool"].append(a)
                parts["target_test"].append(b)
            else:
                a, b = _time_split(idx, 0.9, GAP)
                parts["source_train"].append(a)
                parts["source_val"].append(b)
    idx = {k: np.concatenate(v) for k, v in parts.items()}

    mean = X[idx["source_train"]].mean(axis=(0, 2), keepdims=True)
    std = X[idx["source_train"]].std(axis=(0, 2), keepdims=True) + 1e-6

    split = {"target_subject": int(target_subject)}
    for k, i in idx.items():
        split[k] = ((X[i] - mean) / std).astype(np.float32), y[i]
    return split


def sample_per_class(X, y, k, rng):
    """Draw k labelled windows per class (k == "all" returns everything)."""
    if k == "all":
        return X, y
    chosen = []
    for c in range(NUM_CLASSES):
        idx = np.where(y == c)[0]
        chosen.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    chosen = np.sort(np.concatenate(chosen))
    return X[chosen], y[chosen]


def one_hot(y, num_classes=NUM_CLASSES):
    out = np.zeros((len(y), num_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out
