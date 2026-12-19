# DO NOT import any additional 3rd party external libraries as they will not
# be available to AutoLab and are not needed (or allowed)

import numpy as np


class GlobalAvgPool1d():
    """
    Global average pooling over the time axis.

    Averages every channel over all time steps, so the output no longer
    depends on the input width. Used in Part 3 between the last conv layer
    and the linear classifier head.
    """

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_width)
        Return:
            Z (np.array): (batch_size, in_channels)
        """
        self.input_width = None  # TODO

        Z = None  # TODO

        return NotImplemented

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, in_channels)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_width)
        """
        dLdA = None  # TODO

        return NotImplemented
