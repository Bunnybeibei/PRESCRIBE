import torch
from torch import nn
import src.distributions as D
from src.utils import chunk_squeeze_last
from ._base import Output


def precision_to_scale_tril(P):
    Lf = torch.cholesky(torch.flip(P, (-1, -2)))
    L = torch.inverse(torch.transpose(torch.flip(Lf, (-1, -2)), -1, -2))
    return (
        L.tril()
    )  # torch.inverse of a triangular is not a triangular due to precision


class NormalOutput(Output):
    """
    Normal output with Normal Gamma prior. The prior yields a mean of 0 and a scale of 10.
    """

    def __init__(self, dim: int):
        """
        Args:
            dim: The dimension of the latent space.
        """
        super().__init__()
        self.linear = nn.Linear(dim, 2)
        self.prior = D.NormalGammaPrior(mean=0, scale=10, evidence=1)

    def forward(self, x: torch.Tensor) -> D.Likelihood:
        z = self.linear.forward(x)
        loc, log_precision = chunk_squeeze_last(z)
        return D.Normal(loc, log_precision.exp() + 1e-10)


class MultiNormalOutput(Output):
    """
    Multivariate normal output with Normal Wishart prior. The prior yields a mean of 0 and a scale of 1.
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,  # Not necessary the gene number
        use_prior: bool = False,
        evidence: float = 1,
        data_name: str = None,
    ):
        """
        Args:
            dim: The dimension of the latent space.
        """
        super().__init__()
        self.use_prior = use_prior
        self.output1 = nn.Linear(latent_dim, output_dim)  # mu
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.output2 = nn.Linear(
                latent_dim, output_dim * (output_dim + 1) // 2
            )  # \tilde \nu L
        self.prior = D.NormalWishartPrior(evidence=evidence, N=output_dim, use_prior=use_prior, data_name=data_name)

    def forward(
        self,
        z: torch.Tensor,
    ) -> D.Likelihood:
        
        # \chi_1 (batch_size, output_dim)
        loc = self.output1(z)

        # \tilde\nu L (batch_size, output_dim * (output_dim + 1) // 2)
        precision_l = self.output2(z)
        # \tilde\nu L (batch_size, output_dim, output_dim)
        precision_l = self.output_to_lower_triangular(precision_l, self.output_dim)
        for i in range(precision_l.shape[1]):
            precision_l[:, i, i] = precision_l[
                :, i, i
            ].exp()  # \tilde\nu L ensure positive definite

        # # \nu L ensure proper value
        # precision_l = torch.clamp(precision_l, min=1e-8, max=1e8)

        # \tilde\nu^{2} LL^{T} (batch_size, output_dim, output_dim)
        precision = torch.bmm(precision_l, precision_l.transpose(1, 2))

        return D.MultivariateNormal(loc=loc, precision=precision, scale_tril_p=precision_l)

    def output_to_lower_triangular(self, output, n: int):
        lower_triangular = torch.zeros((output.size(0), n, n), device=output.device, dtype=output.dtype)

        indices = torch.tril_indices(n, n)
        lower_triangular[:, indices[0], indices[1]] = output.view(output.size(0), -1)

        return lower_triangular
