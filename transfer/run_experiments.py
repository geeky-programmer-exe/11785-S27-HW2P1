"""
Runs every Part 3 experiment for YOUR target subject and writes results.json.
Do not modify. Usage, from the handout root:

    python transfer/run_experiments.py

You submit results.json together with your code. The autograder re-runs part of
this with your code and checks that the numbers match.
"""
import json
import platform
import sys
import time

import numpy as np

import _paths
import config
from data import (load_har, make_split, sample_per_class, target_subject_for,
                  seed_for, BUDGETS, NUM_REPEATS)
from train import evaluate
from transfer import pretrain, finetune


def draw_seed(base_seed, budget, rep):
    b = BUDGETS.index(budget)
    return base_seed + 7919 * (b + 1) + 104729 * (rep + 1)


def finetune_seed(base_seed, rep):
    return base_seed + 31 * (rep + 1)


def run_one(state, split, base_seed, mode, budget, rep):
    Xp, yp = split["target_pool"]
    Xt, yt = split["target_test"]
    Xf, yf = sample_per_class(Xp, yp, budget, np.random.default_rng(draw_seed(base_seed, budget, rep)))
    model = finetune(state, Xf, yf, mode, seed=finetune_seed(base_seed, rep))
    return evaluate(model, Xt, yt), model


def run_all(andrew_id, data, subject=None, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    t_start = time.time()
    subject = subject or target_subject_for(andrew_id)
    base_seed = seed_for(andrew_id)
    split = make_split(data, subject)

    log(f"Target subject {subject}: pool={len(split['target_pool'][1])} test={len(split['target_test'][1])} windows")
    model, info = pretrain(split, base_seed)
    state = model.state_dict()
    n_params = model.num_params()
    log(f"Pretrained in {info['seconds']:.1f}s, {n_params} params, source val acc {info['source_val_acc']:.3f}")

    res = {
        "andrew_id": andrew_id, "target_subject": int(subject), "num_params": n_params,
        "config": {"MODEL": config.MODEL, "PRETRAIN": config.PRETRAIN,
                   "FINETUNE": config.FINETUNE, "SCRATCH": config.SCRATCH},
        "pretrain": {"source_val_acc": info["source_val_acc"], "seconds": info["seconds"],
                     "train_loss": [float(v) for v in info["train_loss"]]},
    }

    Xt, yt = split["target_test"]
    res["zero_shot"] = evaluate(finetune(state, None, None, "zero_shot", seed=0), Xt, yt)
    log(f"zero-shot: {res['zero_shot']:.3f}")

    curve = {}
    for mode in ("scratch", "linear_probe", "full"):
        curve[mode] = {}
        for budget in BUDGETS:
            accs = [run_one(state, split, base_seed, mode, budget, r)[0] for r in range(NUM_REPEATS)]
            curve[mode][str(budget)] = accs
            log(f"{mode:13s} budget={str(budget):4s} acc={np.mean(accs):.3f} +- {np.std(accs):.3f}")
    res["budget_curve"] = curve

    res["total_seconds"] = time.time() - t_start
    res["env"] = {"python": platform.python_version(), "numpy": np.__version__}
    return res


if __name__ == "__main__":
    if not config.ANDREW_ID:
        sys.exit("Set ANDREW_ID in transfer/config.py first.")
    results = run_all(config.ANDREW_ID, load_har())
    with open(_paths.RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {_paths.RESULTS_PATH} ({results['total_seconds']:.0f}s total)")
