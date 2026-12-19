"""
Part 3 autograder. Run from the handout root:

    python autograder/runner_transfer.py

Needs data/har.npz (python transfer/prepare_har.py) for sections 8.7-8.8.
"""
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
for p in ("autograder", "mytorch", "mytorch/nn", "models", "transfer"):
    sys.path.append(os.path.join(ROOT, p))

from helpers import run_tests
from hw2p1_autograder_flags import *

torch.set_default_dtype(torch.float64)

MAX_PARAMS = 50_000
SPEED_LIMIT_X = 10.0           # Conv1d fwd+bwd must be <= this many calibration units
PRETRAIN_LIMIT_X = 6000.0      # pretraining must be <= this many calibration units ...
PRETRAIN_LIMIT_FLOOR_S = 120.0  # ... or this many seconds, whichever is larger
SOURCE_VAL_MARGIN = 0.03       # pretraining quality vs. the worst reference seed
FINETUNE_MARGIN = 0.05         # 10-label full fine-tuning vs. the worst reference seed
REPRO_TOL = 0.02
FORBIDDEN = re.compile(r"^\s*(import|from)\s+(torch|tensorflow|jax|keras|sklearn|numba|cupy|"
                       r"scipy\.signal|scipy\.ndimage)\b", re.M)

def close(a, b, name, rtol=1e-4, atol=1e-5):
    a = np.asarray(a, dtype=np.float64)
    b = b.detach().numpy() if torch.is_tensor(b) else np.asarray(b, dtype=np.float64)
    if a.size != b.size or not np.allclose(a.reshape(b.shape), b, rtol=rtol, atol=atol):
        print(f"Mismatch in {name}")
        print("  yours   :", a.ravel()[:6], "shape", a.shape)
        print("  expected:", b.ravel()[:6], "shape", b.shape)
        return False
    return True


def calibration_seconds():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((256, 1024)).astype(np.float32)
    b = rng.standard_normal((1024, 256)).astype(np.float32)
    best = 1e9
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(10):
            a @ b
        best = min(best, time.perf_counter() - t)
    return best


def scan_forbidden_imports():
    bad = []
    for d in ("mytorch", "models", "transfer"):
        for dirpath, _, files in os.walk(os.path.join(ROOT, d)):
            for f in files:
                if f.endswith(".py"):
                    path = os.path.join(dirpath, f)
                    if FORBIDDEN.search(open(path, encoding="utf-8", errors="ignore").read()):
                        bad.append(os.path.relpath(path, ROOT))
    if bad:
        print("Forbidden framework imports found in:", bad)
    return not bad


# --------------------------------------------------------------------------- 8.1
def test_gap():
    from gap import GlobalAvgPool1d
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((rng.integers(1, 6), rng.integers(1, 9), rng.integers(3, 40)))
        G = rng.standard_normal(A.shape[:2])
        layer = GlobalAvgPool1d()
        Z = layer.forward(A)
        dA = layer.backward(G)
        tA = torch.tensor(A, requires_grad=True)
        tZ = tA.mean(dim=2)
        (tZ * torch.tensor(G)).sum().backward()
        if not (close(Z, tZ, "GAP forward") and close(dA, tA.grad, "GAP backward")):
            return False
    return True


# --------------------------------------------------------------------------- 8.2
class _Holder:
    pass


def _optimizer_test(make_mine, make_torch, steps=6):
    rng = np.random.default_rng(7)
    shapes = [(4, 3, 5), (4,), (6, 4), (6, 1)]
    holders, tparams = [], []
    for s in shapes:
        h = _Holder()
        h.W = rng.standard_normal(s)
        h.dLdW = np.zeros(s)
        holders.append(h)
        tparams.append(torch.tensor(h.W.copy(), requires_grad=True))
    opt = make_mine([(h, "W", "dLdW") for h in holders])
    topt = make_torch(tparams)
    for step in range(steps):
        for h, tp in zip(holders, tparams):
            g = rng.standard_normal(h.W.shape)
            h.dLdW = g.copy()              # re-assigned on purpose, like layers do
            tp.grad = torch.tensor(g)
        opt.step()
        topt.step()
        for i, (h, tp) in enumerate(zip(holders, tparams)):
            if not close(h.W, tp, f"param {i} after step {step + 1}", rtol=1e-6, atol=1e-8):
                return False
    return True


def test_sgd():
    from optim import SGD
    for mom, wd in ((0.0, 0.0), (0.9, 0.0), (0.8, 0.01)):
        ok = _optimizer_test(lambda p: SGD(p, lr=0.05, momentum=mom, weight_decay=wd),
                             lambda p: torch.optim.SGD(p, lr=0.05, momentum=mom, weight_decay=wd))
        if not ok:
            print(f"(momentum={mom}, weight_decay={wd})")
            return False
    return True


# --------------------------------------------------------------------------- 8.3
ARCHS = [
    dict(channels=(8, 16), kernel_sizes=(3, 5), strides=(1, 2)),
    dict(channels=(6, 8, 10), kernel_sizes=(5, 3, 3), strides=(2, 1, 2)),
]


def _make(arch, seed=0, in_ch=9, ncls=6):
    from har_cnn import HARCNN
    return HARCNN(in_ch, ncls, rng=np.random.default_rng(seed), **arch)


def _torch_twin(m):
    convs = []
    prev = m.in_channels
    for conv, c, k, s in zip(m.conv_layers, m.channels, m.kernel_sizes, m.strides):
        tc = nn.Conv1d(prev, c, k, stride=s, padding=k // 2)
        tc.weight = nn.Parameter(torch.tensor(np.asarray(conv.conv1d_stride1.W, np.float64)))
        tc.bias = nn.Parameter(torch.tensor(np.asarray(conv.conv1d_stride1.b, np.float64).reshape(-1)))
        convs.append(tc)
        prev = c
    lin = nn.Linear(prev, m.num_classes)
    lin.weight = nn.Parameter(torch.tensor(np.asarray(m.head.W, np.float64)))
    lin.bias = nn.Parameter(torch.tensor(np.asarray(m.head.b, np.float64).reshape(-1)))

    def fwd(x):
        acts = [x]
        for tc in convs:
            x = torch.relu(tc(x))
            acts.append(x)
        return lin(x.mean(dim=2)), acts
    return convs, lin, fwd


def test_harcnn():
    from har_cnn import he_conv_init, init_linear
    for ai, arch in enumerate(ARCHS):
        m = _make(arch, seed=ai)
        # structure + deterministic init order
        if len(m.conv_layers) != len(arch["channels"]) or len(m.activations) != len(m.conv_layers):
            print("Wrong number of conv layers / activations")
            return False
        rng = np.random.default_rng(ai)
        init = he_conv_init(rng)
        prev = 9
        for i, (c, k) in enumerate(zip(arch["channels"], arch["kernel_sizes"])):
            if not close(m.conv_layers[i].conv1d_stride1.W, init(c, prev, k), f"conv{i} init"):
                print("Build conv layers in order with he_conv_init(rng), then the head.")
                return False
            prev = c
        if np.asarray(m.head.W).shape != (6, prev):
            print("Head W should have shape (num_classes, channels[-1])")
            return False

        convs, lin, fwd = _torch_twin(m)
        rng = np.random.default_rng(100 + ai)
        X = rng.standard_normal((5, 9, 37)).astype(np.float32)
        G = rng.standard_normal((5, 6))
        Z = m.forward(X)
        dX = m.backward(G.astype(np.float32))
        tX = torch.tensor(X.astype(np.float64), requires_grad=True)
        tZ, _ = fwd(tX)
        (tZ * torch.tensor(G)).sum().backward()
        ok = close(Z, tZ, "HARCNN forward") and close(dX, tX.grad, "HARCNN dLdX")
        for i, (conv, tc) in enumerate(zip(m.conv_layers, convs)):
            ok = ok and close(conv.conv1d_stride1.dLdW, tc.weight.grad, f"conv{i} dLdW")
            ok = ok and close(conv.conv1d_stride1.dLdb, tc.bias.grad, f"conv{i} dLdb")
        ok = ok and close(m.head.dLdW, lin.weight.grad, "head dLdW") and close(m.head.dLdb, lin.bias.grad, "head dLdb")
        if not ok:
            return False
    return True


# --------------------------------------------------------------------------- 8.4
def test_freeze_state():
    from optim import SGD
    arch = ARCHS[1]
    m = _make(arch, seed=3)
    L = len(arch["channels"])
    rng = np.random.default_rng(4)
    X = rng.standard_normal((4, 9, 33)).astype(np.float32)
    G = rng.standard_normal((4, 6)).astype(np.float32)

    # parameters() ordering with nothing frozen
    params = m.parameters()
    expected = []
    for conv in m.conv_layers:
        expected += [(conv.conv1d_stride1, "W", "dLdW"), (conv.conv1d_stride1, "b", "dLdb")]
    expected += [(m.head, "W", "dLdW"), (m.head, "b", "dLdb")]
    if [(id(o), v, g) for o, v, g in params] != [(id(o), v, g) for o, v, g in expected]:
        print("parameters() has the wrong content or order")
        return False

    # state_dict returns copies
    sd = m.state_dict()
    keys = {f"conv{i}.{p}" for i in range(L) for p in "Wb"} | {"head.W", "head.b"}
    if set(sd) != keys:
        print("state_dict keys:", sorted(sd), "expected", sorted(keys))
        return False
    m.conv_layers[0].conv1d_stride1.W += 1.0
    if np.allclose(sd["conv0.W"], m.conv_layers[0].conv1d_stride1.W):
        print("state_dict must return copies")
        return False
    m.load_state_dict(sd)
    sd["conv0.W"] += 5.0
    if np.allclose(sd["conv0.W"], m.conv_layers[0].conv1d_stride1.W):
        print("load_state_dict must store copies")
        return False
    sd["conv0.W"] -= 5.0
    ref = m.forward(X)
    m2 = _make(arch, seed=99)
    m2.load_state_dict(sd)
    if not close(m2.forward(X), ref, "forward after load_state_dict"):
        return False

    # freeze: params, gradient shape, frozen weights untouched by training
    for k in range(L + 1):
        m = _make(arch, seed=5)
        m.freeze(k)
        if len(m.parameters()) != 2 * (L - k) + 2:
            print(f"freeze({k}): parameters() should have {2 * (L - k) + 2} entries")
            return False
        before = m.state_dict()
        opt = SGD(m.parameters(), lr=0.1)
        for _ in range(2):
            m.forward(X)
            d = m.backward(G)
            opt.step()
        # recompute the true activation width entering layer k
        A = X
        for i in range(k):
            A = m.activations[i].forward(m.conv_layers[i].forward(A))
        if d is None or tuple(np.shape(d)) != A.shape:
            print(f"freeze({k}): backward should return dL/d(input of conv layer {k}), shape {A.shape}")
            return False
        after = m.state_dict()
        for i in range(L):
            changed = not np.allclose(before[f"conv{i}.W"], after[f"conv{i}.W"])
            if (i < k) == changed:
                print(f"freeze({k}): conv{i} should {'NOT ' if i < k else ''}change during training")
                return False
        if np.allclose(before["head.W"], after["head.W"]):
            print(f"freeze({k}): the head must always train")
            return False

    return True


# --------------------------------------------------------------------------- 8.5
def test_conv_speed():
    from Conv1d import Conv1d
    rng = np.random.default_rng(0)
    X = rng.standard_normal((64, 32, 128)).astype(np.float32)
    conv = Conv1d(32, 64, 5, 2, padding=2,
                  weight_init_fn=lambda o, i, k: rng.standard_normal((o, i, k)).astype(np.float32),
                  bias_init_fn=lambda o: np.zeros(o, np.float32))
    dZ = rng.standard_normal(conv.forward(X).shape).astype(np.float32)
    calib = calibration_seconds()
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        conv.forward(X)
        conv.backward(dZ)
        best = min(best, time.perf_counter() - t)
        if best > 30 * calib * SPEED_LIMIT_X:
            break
    ratio = best / calib
    print(f"Conv1d fwd+bwd: {best * 1000:.1f} ms = {ratio:.1f} calibration units (limit {SPEED_LIMIT_X:.0f})")
    return ratio <= SPEED_LIMIT_X


# --------------------------------------------------------------------------- 8.6
def test_train_utils():
    from train import train_epoch, predict, iterate_minibatches
    from optim import SGD
    from loss import CrossEntropyLoss
    m = _make(dict(channels=(8,), kernel_sizes=(3,), strides=(1,)), seed=0)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 120)
    X = rng.standard_normal((120, 9, 16)).astype(np.float32) * 0.3
    X[np.arange(120), y, :] += 2.0            # class c lights up channel c
    pred = predict(m, X, batch_size=7)
    if np.shape(pred) != (120,) or not np.array_equal(pred, m.forward(X).argmax(axis=1)):
        print("predict should return argmax class indices for every row")
        return False
    opt = SGD(m.parameters(), lr=0.2, momentum=0.9)
    losses = [train_epoch(m, CrossEntropyLoss(), opt, X, y, 16, np.random.default_rng(1)) for _ in range(15)]
    if not isinstance(losses[0], float):
        print("train_epoch should return a Python float")
        return False
    acc = (predict(m, X) == y).mean()
    print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}, train acc {acc:.2f}")
    return losses[-1] < 0.5 * losses[0] and acc > 0.9


# --------------------------------------------------------------------------- 8.7 / 8.8
_cache = {}


def _data():
    if "data" not in _cache:
        from data import load_har
        import _paths
        if not os.path.exists(_paths.DATA_PATH):
            raise FileNotFoundError("data/har.npz missing: run python transfer/prepare_har.py")
        _cache["data"] = load_har()
    return _cache["data"]


def _andrew_id():
    import config
    if not config.ANDREW_ID:
        raise ValueError("Set ANDREW_ID in transfer/config.py")
    return config.ANDREW_ID.strip().lower()


def _thresholds():
    path = os.path.join(ROOT, "autograder", "transfer_thresholds.json")
    with open(path) as f:
        t = json.load(f)
    if t.get("synthetic_data"):
        print("WARNING: transfer_thresholds.json was computed on SYNTHETIC data. "
              "Instructors: regenerate it on the real dataset before release.")
    return t


def _pretrained():
    """Pretrain once on the student's own target subject; shared by 8.7 and 8.8."""
    if "pre" not in _cache:
        from data import make_split, target_subject_for, seed_for
        from transfer import pretrain
        aid = _andrew_id()
        subj = target_subject_for(aid)
        split = make_split(_data(), subj)
        calib = calibration_seconds()
        model, info = pretrain(split, seed_for(aid))
        _cache["pre"] = dict(aid=aid, subj=subj, split=split, model=model, info=info,
                             state=model.state_dict(), calib=calib)
    return _cache["pre"]


def test_end_to_end():
    import run_experiments as rx
    from train import evaluate
    from transfer import finetune
    if not scan_forbidden_imports():
        return False
    p = _pretrained()
    subj, split, model, info, state = p["subj"], p["split"], p["model"], p["info"], p["state"]
    ref = _thresholds()["subjects"].get(str(subj))
    if ref is None:
        raise KeyError(f"No reference thresholds for subject {subj}: re-run calibrate_thresholds.py")
    from data import seed_for
    base_seed = seed_for(p["aid"])
    limit = max(PRETRAIN_LIMIT_FLOOR_S, PRETRAIN_LIMIT_X * p["calib"])
    n_params = model.num_params()
    Xt, yt = split["target_test"]
    zs = evaluate(finetune(state, None, None, "zero_shot", seed=0), Xt, yt)
    ft = float(np.mean([rx.run_one(state, split, base_seed, "full", 10, r)[0] for r in range(3)]))
    need_src = min(ref["source_val_acc"]) - SOURCE_VAL_MARGIN
    need_ft = min(ref["full_10"]) - FINETUNE_MARGIN
    checks = [n_params <= MAX_PARAMS, info["seconds"] <= limit,
              info["source_val_acc"] >= need_src, ft >= need_ft]
    mark = lambda ok: "ok" if ok else "FAIL"
    print(f"Target subject: {subj}")
    print(f"  params          {n_params} (limit {MAX_PARAMS}) {mark(checks[0])}")
    print(f"  pretrain time   {info['seconds']:.0f}s (limit {limit:.0f}s on this machine) {mark(checks[1])}")
    print(f"  source val acc  {info['source_val_acc']:.3f} (need >= {need_src:.3f}) {mark(checks[2])}")
    print(f"  full ft @10     {ft:.3f} (need >= {need_ft:.3f}) {mark(checks[3])}")
    print(f"  zero-shot       {zs:.3f} (reported only; reference range "
          f"{min(ref['zero_shot']):.3f}-{max(ref['zero_shot']):.3f})")
    return all(checks)


def test_results():
    import run_experiments as rx
    import config
    from data import target_subject_for, seed_for, BUDGETS, NUM_REPEATS
    from train import evaluate
    from transfer import finetune
    path = os.path.join(ROOT, "results.json")
    if not os.path.exists(path):
        print("results.json not found: run python transfer/run_experiments.py")
        return False
    res = json.load(open(path))
    aid = _andrew_id()
    checks = [
        (res.get("andrew_id", "").lower() == aid, "andrew_id does not match config.ANDREW_ID"),
        (res.get("target_subject") == target_subject_for(aid), "target_subject does not match your Andrew ID"),
        (res.get("config", {}).get("MODEL") is not None and
         json.loads(json.dumps(res["config"])) == json.loads(json.dumps(
             {"MODEL": config.MODEL, "PRETRAIN": config.PRETRAIN,
              "FINETUNE": config.FINETUNE, "SCRATCH": config.SCRATCH})),
         "config in results.json differs from transfer/config.py: re-run run_experiments.py"),
        (all(len(res.get("budget_curve", {}).get(m, {}).get(str(b), [])) == NUM_REPEATS
             for m in ("scratch", "linear_probe", "full") for b in BUDGETS), "budget_curve incomplete"),
        (res.get("num_params", 10 ** 9) <= MAX_PARAMS, "too many parameters"),
    ]
    for ok, msg in checks:
        if not ok:
            print(msg)
            return False

    # re-run a slice of the experiments and compare
    p = _pretrained()
    split, info, state = p["split"], p["info"], p["state"]
    base_seed = seed_for(aid)
    Xt, yt = split["target_test"]
    pairs = [
        ("pretrain source_val_acc", info["source_val_acc"], res["pretrain"]["source_val_acc"]),
        ("zero_shot", evaluate(finetune(state, None, None, "zero_shot", seed=0), Xt, yt), res["zero_shot"]),
        ("full @10 rep0", rx.run_one(state, split, base_seed, "full", 10, 0)[0], res["budget_curve"]["full"]["10"][0]),
        ("linear_probe @1 rep1", rx.run_one(state, split, base_seed, "linear_probe", 1, 1)[0],
         res["budget_curve"]["linear_probe"]["1"][1]),
    ]
    ok = True
    for name, mine, theirs in pairs:
        good = abs(mine - theirs) <= REPRO_TOL
        print(f"  {name:24s} rerun {mine:.3f} vs results.json {theirs:.3f} {'ok' if good else 'MISMATCH'}")
        ok = ok and good
    return ok


tests = []
for flag, name, short, fn, pts in [
    ("DEBUG_AND_GRADE_GAP_flag", "8.1 - GlobalAvgPool1d | 5 points", "GlobalAvgPool1d", test_gap, 5),
    ("DEBUG_AND_GRADE_SGD_flag", "8.2 - SGD with momentum + weight decay | 5 points", "SGD", test_sgd, 5),
    ("DEBUG_AND_GRADE_HARCNN_flag", "8.3 - HARCNN forward/backward | 10 points", "HARCNN", test_harcnn, 10),
    ("DEBUG_AND_GRADE_FREEZE_STATE_flag", "8.4 - Freezing and state_dict | 5 points",
     "Freeze and state", test_freeze_state, 5),
    ("DEBUG_AND_GRADE_CONV_SPEED_flag", "8.5 - Vectorized Conv1d speed | 5 points", "Conv1d speed", test_conv_speed, 5),
    ("DEBUG_AND_GRADE_TRAIN_UTILS_flag", "8.6 - train_epoch and predict | 5 points", "Train utils", test_train_utils, 5),
    ("DEBUG_AND_GRADE_END_TO_END_flag", "8.7 - Pretrain + fine-tune end to end | 15 points",
     "End to end", test_end_to_end, 15),
    ("DEBUG_AND_GRADE_RESULTS_flag", "8.8 - results.json integrity and reproducibility | 5 points",
     "Results", test_results, 5),
]:
    if globals().get(flag, True):
        tests.append({"name": name, "autolab": short, "handler": fn, "value": pts})

if __name__ == "__main__":
    run_tests(tests)
