# DO NOT import any additional 3rd party external libraries as they will not
# be available to AutoLab and are not needed (or allowed)

import numpy as np

"""
Optimizers for Part 3.

A "parameter" is a tuple (obj, value_name, grad_name), e.g.

    (conv.conv1d_stride1, "W", "dLdW")

meaning the current value lives in obj.W and its gradient in obj.dLdW.
We refer to parameters by attribute name (not by array) because your layers
may re-assign self.W / self.dLdW to new arrays. Always read the gradient with
getattr(...) at step time and write the new value back with setattr(...).

SGD must match torch.optim.SGD exactly (dampening=0, nesterov=False).
Weight decay is classic L2 regularization added to the gradient.
"""


class SGD:
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

        # One velocity buffer per parameter (same shape as the parameter).
        self.velocity = None  # TODO

    def zero_grad(self):
        # Do not modify this method
        for obj, _, grad_name in self.params:
            g = getattr(obj, grad_name, None)
            if g is not None:
                g.fill(0.0)

    def step(self):
        """
        For each parameter p with gradient g:
            g <- g + weight_decay * p
            v <- momentum * v + g          (v starts at 0)
            p <- p - lr * v
        If momentum == 0 this is plain SGD.
        """
        # TODO
        raise NotImplementedError
