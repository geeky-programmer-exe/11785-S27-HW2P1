# DO NOT import any additional 3rd party external libraries as they will not
# be available to AutoLab and are not needed (or allowed)

import os
import sys
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('mytorch', os.path.join('mytorch', 'nn')):
    if os.path.join(_ROOT, _p) not in sys.path:
        sys.path.append(os.path.join(_ROOT, _p))

from Conv1d import Conv1d
from linear import Linear
from activation import ReLU
from gap import GlobalAvgPool1d


# ---------------------------------------------------------------------------
# Initialization helpers. Do not modify: the autograder relies on them being
# deterministic given the rng you pass in.
# ---------------------------------------------------------------------------

def he_conv_init(rng):
    def init(out_channels, in_channels, kernel_size):
        std = np.sqrt(2.0 / (in_channels * kernel_size))
        return rng.normal(0.0, std, (out_channels, in_channels, kernel_size)).astype(np.float32)
    return init


def zeros_init(out_channels):
    return np.zeros(out_channels, dtype=np.float32)


def init_linear(linear, rng):
    """Re-initialize a Linear layer in place (keeps whatever shapes your Linear uses)."""
    in_features = linear.W.shape[1]
    linear.W = rng.normal(0.0, np.sqrt(1.0 / in_features), linear.W.shape).astype(np.float32)
    linear.b = np.zeros(linear.b.shape, dtype=np.float32)


class HARCNN:
    """
    1D CNN for Human Activity Recognition.

        input (N, in_channels, T)
          -> [Conv1d -> ReLU] x L          (padding = kernel_size // 2)
          -> GlobalAvgPool1d               (N, channels[-1])
          -> Linear head                   (N, num_classes)   <- logits, no softmax

    Attribute names below are checked by the autograder. Do not rename them.
        self.conv_layers  : list of Conv1d
        self.activations  : list of ReLU (same length as conv_layers)
        self.pool         : GlobalAvgPool1d
        self.head         : Linear
        self.num_frozen   : int, number of leading conv layers that are frozen
    """

    def __init__(self, in_channels, num_classes, channels, kernel_sizes, strides, rng):
        assert len(channels) == len(kernel_sizes) == len(strides)
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.channels = list(channels)
        self.kernel_sizes = list(kernel_sizes)
        self.strides = list(strides)
        self.num_frozen = 0

        # TODO: build the layers.
        #   - Conv layer i maps (in_channels if i == 0 else channels[i-1]) -> channels[i]
        #     with kernel_sizes[i], strides[i], padding = kernel_sizes[i] // 2,
        #     weight_init_fn = he_conv_init(rng), bias_init_fn = zeros_init.
        #     Build the layers in order (layer 0 first) so the rng is consumed
        #     in the same order as the reference.
        #   - One ReLU per conv layer.
        #   - A GlobalAvgPool1d.
        #   - A Linear head channels[-1] -> num_classes, initialized with
        #     init_linear(self.head, rng) AFTER all conv layers are built.
        self.conv_layers = None  # TODO
        self.activations = None  # TODO
        self.pool = None  # TODO
        self.head = None  # TODO

    @property
    def num_layers(self):
        return len(self.conv_layers)

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, T)
        Return:
            logits (np.array): (batch_size, num_classes)
        """
        # TODO
        raise NotImplementedError

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): gradient of the loss w.r.t. the logits, (batch_size, num_classes)
        Return:
            The gradient w.r.t. the input of the first TRAINABLE conv layer.
            (If nothing is frozen, that is the gradient w.r.t. the network input.)

        Backpropagate through the head, the pool, and the trainable conv layers.
        Frozen layers never get updated, so think about whether you need to
        backpropagate through them at all. (You will be asked about this.)
        """
        # TODO
        raise NotImplementedError

    def parameters(self):
        """
        Return the TRAINABLE parameters as a list of (obj, value_name, grad_name)
        tuples, in this order:
            for each unfrozen conv layer i (in increasing i):
                (conv_layers[i].conv1d_stride1, "W", "dLdW"),
                (conv_layers[i].conv1d_stride1, "b", "dLdb"),
            then (head, "W", "dLdW"), (head, "b", "dLdb").
        The head is always trainable.
        """
        # TODO
        raise NotImplementedError

    def freeze(self, k):
        """Freeze the first k conv layers (0 <= k <= num_layers). k = 0 unfreezes everything."""
        # TODO
        raise NotImplementedError

    def state_dict(self):
        """
        Return a dict of COPIES of all weights (frozen or not):
            "conv{i}.W", "conv{i}.b" for every conv layer, "head.W", "head.b".
        """
        # TODO
        raise NotImplementedError

    def load_state_dict(self, state):
        """Load weights from a dict produced by state_dict(). Store copies, not references."""
        # TODO
        raise NotImplementedError

    def num_params(self):
        # Do not modify this method
        total = 0
        for conv in self.conv_layers:
            total += conv.conv1d_stride1.W.size + conv.conv1d_stride1.b.size
        total += self.head.W.size + self.head.b.size
        return int(total)
