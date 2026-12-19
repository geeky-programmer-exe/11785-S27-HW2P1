"""
Pretraining and fine-tuning for Part 3. Implement pretrain and finetune.
"""
import time
import numpy as np

import _paths
import config
from har_cnn import HARCNN
from train import fit, evaluate
from data import NUM_CLASSES

MODES = ("zero_shot", "scratch", "linear_probe", "full")


def build_model(rng, model_cfg=None):
    # Do not modify
    model_cfg = model_cfg or config.MODEL
    return HARCNN(in_channels=9, num_classes=NUM_CLASSES, rng=rng, **model_cfg)


def pretrain(split, seed):
    """
    Train a freshly initialized model on split["source_train"] with config.PRETRAIN.

    Create rng = np.random.default_rng(seed) once, at the top, and use it for
    both model initialization and fit().

    Return (model, info) where info is a dict with at least:
        "source_val_acc" : accuracy on split["source_val"]
        "train_loss"     : list of per-epoch losses returned by fit()
        "seconds"        : wall-clock time spent pretraining
    """
    # TODO
    raise NotImplementedError


def finetune(pretrained_state, X, y, mode, seed):
    """
    Adapt to the target subject using only the labelled windows (X, y).

    mode:
      "zero_shot"    : pretrained weights, no training at all
      "scratch"      : a NEW randomly initialized model (ignore pretrained_state),
                       nothing frozen, trained with config.SCRATCH
      "linear_probe" : pretrained weights, ALL conv layers frozen, train with config.FINETUNE
      "full"         : pretrained weights, nothing frozen, train with config.FINETUNE
    For "zero_shot", X and y are None.

    Create rng = np.random.default_rng(seed) once, at the top, and use it for
    everything random here (model init, batch order).
    Return the adapted model.
    """
    assert mode in MODES
    # TODO
    raise NotImplementedError
