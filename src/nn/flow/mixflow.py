from ._base import NormalizingFlow
from .transforms import MixTransform


class MixFlow(NormalizingFlow):
    """
    Normalizing flow that consists purely of a series of radial transforms.
    """

    def __init__(self, dim: int, num_layers: int = 8, flow_size: float = 0.5, n_hidden: int = 2, maf_layers: int = None):
        """
        Args:
            dim: The input dimension of the normalizing flow.
            num_layers: The number of sequential radial transforms.
        """
        if maf_layers is None:
            maf_layers = num_layers // 2
        radial_layers = num_layers - maf_layers
        transforms = MixTransform(
            dim, maf_layers, radial_layers, flow_size, n_hidden).transforms
        super().__init__(transforms)
