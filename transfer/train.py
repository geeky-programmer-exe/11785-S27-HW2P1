"""
Training utilities for Part 3. Implement train_epoch and predict.
Only numpy and your own mytorch code may be used.
"""
import numpy as np

import _paths
from optim import SGD
from loss import CrossEntropyLoss
from data import one_hot, NUM_CLASSES


def iterate_minibatches(X, y, batch_size, rng, shuffle=True):
    # Do not modify
    idx = rng.permutation(len(X)) if shuffle else np.arange(len(X))
    for start in range(0, len(X), batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]


def make_optimizer(params, cfg):
    # Do not modify
    return SGD(params, lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])


def train_epoch(model, criterion, optimizer, X, y, batch_size, rng):
    """
    One pass over (X, y) in shuffled mini-batches (use iterate_minibatches with the given rng).
    For each batch: forward -> loss (criterion needs one-hot labels) -> backward -> optimizer step.
    Return the mean of the per-batch losses (a Python float).
    """
    # TODO
    raise NotImplementedError


def predict(model, X, batch_size=512):
    """Return predicted class indices, shape (len(X),). Process X in chunks of batch_size."""
    # TODO
    raise NotImplementedError


def evaluate(model, X, y, batch_size=512):
    # Do not modify
    return float((predict(model, X, batch_size) == y).mean())


def fit(model, X, y, cfg, rng):
    """
    Do not modify. Builds the optimizer over model.parameters() (so freeze the
    model BEFORE calling fit) and trains for cfg["epochs"] epochs.
    Returns the list of per-epoch mean losses.
    """
    optimizer = make_optimizer(model.parameters(), cfg)
    criterion = CrossEntropyLoss()
    history = []
    for _ in range(cfg["epochs"]):
        history.append(train_epoch(model, criterion, optimizer, X, y, cfg["batch_size"], rng))
    return history
