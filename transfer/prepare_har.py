"""
Downloads UCI HAR and writes data/har.npz. Do not modify. Usage, from the handout root:

    python transfer/prepare_har.py                 # downloads from UCI
    python transfer/prepare_har.py --zip path.zip  # use a zip you downloaded yourself
"""
import argparse
import io
import os
import urllib.request
import zipfile

import numpy as np

import _paths

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]


def open_inner(raw):
    zf = zipfile.ZipFile(io.BytesIO(raw))
    names = zf.namelist()
    if not any("Inertial Signals" in n for n in names):
        inner = [n for n in names if n.endswith("UCI HAR Dataset.zip")]
        if not inner:
            raise RuntimeError("Unexpected archive layout")
        zf = zipfile.ZipFile(io.BytesIO(zf.read(inner[0])))
    return zf


def read_txt(zf, suffix):
    name = next(n for n in zf.namelist() if n.endswith(suffix) and "__MACOSX" not in n)
    return np.loadtxt(io.BytesIO(zf.read(name)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="path to an already-downloaded UCI HAR zip")
    args = ap.parse_args()

    if args.zip:
        raw = open(args.zip, "rb").read()
    else:
        print("Downloading", URL)
        raw = urllib.request.urlopen(URL).read()
    zf = open_inner(raw)

    Xs, ys, ss = [], [], []
    for part in ("train", "test"):
        X = np.stack([read_txt(zf, f"{part}/Inertial Signals/{sig}_{part}.txt") for sig in SIGNALS], axis=1)
        Xs.append(X.astype(np.float32))
        ys.append(read_txt(zf, f"{part}/y_{part}.txt").astype(np.int64) - 1)
        ss.append(read_txt(zf, f"{part}/subject_{part}.txt").astype(np.int64))
    X, y, s = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)
    order = np.argsort(s, kind="stable")   # group by subject, keep time order inside
    X, y, s = X[order], y[order], s[order]

    os.makedirs(os.path.dirname(_paths.DATA_PATH), exist_ok=True)
    np.savez_compressed(_paths.DATA_PATH, X=X, y=y, subject=s)
    print(f"Wrote {_paths.DATA_PATH}: X{X.shape}, {len(np.unique(s))} subjects")


if __name__ == "__main__":
    main()
