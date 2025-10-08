import torch.nn as nn
import pyblaze.nn as xnn
from pyblaze.utils.stdlib import flatten
from torch import nn


class MixTransform(xnn.NormalizingFlow):
    """
    A normalizing flow consisting of a given number of predefined transform layer types.
    """

    def __init__(self, dim: int, maf_layers: int = 0, radial_layers: int = 0,
                 flow_size: float = 0.5, n_hidden: int = 2,
                 batch_norm: bool = False, activation: nn.Module = nn.LeakyReLU()):
        """
        Initializes a new normalizing flow.

        Parameters
        ----------
        dim: int
            The dimension of the input.
        maf_layers: int, default: 0
            The number of MAF layers.
        radial_layers: int, default: 0
            The number of radial transform layers.
        flow_size: float, default: 0.5
            A multiplier for the hidden dimensions of the MADE model based on the hidden dimension.
        n_hidden: int, default: 2
            The number of hidden layers for MAF transforms.
        batch_norm: bool, default: False
            Whether to apply batch normalization after every MAF layer. If this is not set, MAF
            layers constrain their outputted scale parameter.
        activation: torch.nn.Module, default: nn.LeakyReLU()
            The activation function to use for MAF layers.
        """

        flow_size = int(dim * flow_size)
        super().__init__(flatten([
            [xnn.MaskedAutoregressiveTransform1d(
                dim, *([flow_size] * n_hidden), constrain_scale=not batch_norm,
                activation=activation)] + ([xnn.BatchNormTransform1d(dim, momentum=0.5)] if batch_norm else [])
            for i in range(maf_layers)
        ]) + [
            xnn.RadialTransform(dim) for _ in range(radial_layers)
        ])
