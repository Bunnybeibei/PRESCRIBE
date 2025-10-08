import torch
from torch import nn
from typing import Optional

import src.distributions as D
from src.utils import chunk_squeeze_last
from ._base import Output


def precision_to_scale_tril(P: torch.Tensor) -> torch.Tensor:
    """
    Converts a precision matrix P to the lower-triangular Cholesky factor
    of its inverse (the covariance matrix), also known as the scale_tril.

    The scale_tril L is a lower-triangular matrix such that L @ L.T is the
    covariance matrix.

    Args:
        P: The precision matrix (inverse of covariance). Shape: (..., D, D).

    Returns:
        The lower-triangular scale matrix. Shape: (..., D, D).
    """
    # Note: torch.cholesky is deprecated in favor of torch.linalg.cholesky.
    # The original implementation is kept to preserve specific numerical behavior.
    Lf = torch.cholesky(torch.flip(P, (-1, -2)))
    L = torch.inverse(torch.transpose(torch.flip(Lf, (-1, -2)), -1, -2))
    
    # Force the output to be lower-triangular to correct for numerical precision errors.
    return L.tril()


class NormalOutput(Output):
    """
    Produces a Normal likelihood distribution from a latent representation.

    This output head uses a Normal-Gamma distribution as a conjugate prior,
    which is configured to yield a prior mean of 0 and a scale of 10.
    """

    def __init__(self, dim: int):
        """
        Args:
            dim: The dimension of the input latent space.
        """
        super().__init__()
        self.linear = nn.Linear(dim, 2)
        self.prior = D.NormalGammaPrior(mean=0, scale=10, evidence=1)

    def forward(self, x: torch.Tensor) -> D.Likelihood:
        """
        Maps a latent tensor to the parameters of a Normal distribution.

        Args:
            x: The input latent tensor.

        Returns:
            A Normal distribution likelihood object.
        """
        # Map latent vector to location and log-precision parameters
        z = self.linear(x)
        loc, log_precision = chunk_squeeze_last(z)
        
        # Add a small epsilon for numerical stability
        precision = log_precision.exp() + 1e-10
        
        return D.Normal(loc, precision)


class MultiNormalOutput(Output):
    """
    Produces a Multivariate Normal likelihood from a latent representation.

    This output head uses a Normal-Wishart distribution as a conjugate prior,
    which is configured to yield a prior mean of 0 and a scale of 1.
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        use_prior: bool = False,
        evidence: float = 1,
        data_name: Optional[str] = None,
    ):
        """
        Args:
            latent_dim: The dimension of the input latent space.
            output_dim: The dimension of the output multivariate distribution.
            use_prior: Flag to determine if a data-informed prior should be used.
            evidence: The evidence strength (kappa) for the prior distribution.
            data_name: Identifier for the dataset, used for loading the data-informed prior.
        """
        super().__init__()
        self.use_prior = use_prior
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        # Linear layer for the mean (loc) vector
        self.output1 = nn.Linear(latent_dim, output_dim)
        
        # Linear layer for the lower-triangular Cholesky factor of the precision matrix
        num_tril_elements = output_dim * (output_dim + 1) // 2
        self.output2 = nn.Linear(latent_dim, num_tril_elements)
        
        self.prior = D.NormalWishartPrior(
            evidence=evidence, N=output_dim, use_prior=use_prior, data_name=data_name
        )

    def forward(self, z: torch.Tensor) -> D.Likelihood:
        """
        Maps a latent tensor to the parameters of a MultivariateNormal distribution.

        Args:
            z: The input latent tensor.

        Returns:
            A MultivariateNormal distribution likelihood object.
        """
        # \chi_1: Predict the mean vector
        # Shape: (batch_size, output_dim)
        loc = self.output1(z)

        # Predict the flattened lower-triangular Cholesky factor of the precision matrix
        # \tilde\nu L (batch_size, output_dim * (output_dim + 1) // 2)
        precision_l_flat = self.output2(z)
        
        # Reshape the flat vector into a batch of lower-triangular matrices
        # \tilde\nu L (batch_size, output_dim, output_dim)
        precision_l = self.output_to_lower_triangular(precision_l_flat, self.output_dim)

        # Exponentiate the diagonal elements to ensure the Cholesky factor is valid
        # (i.e., has a positive diagonal), which guarantees the resulting precision
        # matrix is positive definite.
        for i in range(precision_l.shape[1]):
            precision_l[:, i, i] = precision_l[:, i, i].exp()

        # Reconstruct the full precision matrix from its Cholesky factor
        # \tilde\nu^{2} LL^{T} (batch_size, output_dim, output_dim)
        precision = torch.bmm(precision_l, precision_l.transpose(1, 2))

        return D.MultivariateNormal(loc=loc, precision=precision, scale_tril_p=precision_l)

    def output_to_lower_triangular(self, output: torch.Tensor, n: int) -> torch.Tensor:
        """
        Converts a flattened vector of lower-triangular elements into a batch of
        dense lower-triangular matrices.
        
        Args:
            output: A tensor where the last dimension contains the flattened
                    lower-triangular elements. Shape: (batch_size, n*(n+1)//2).
            n: The dimension of the output square matrix.

        Returns:
            A batch of lower-triangular matrices. Shape: (batch_size, n, n).
        """
        # Create a batch of zero-filled square matrices
        lower_triangular = torch.zeros(
            (output.size(0), n, n), device=output.device, dtype=output.dtype
        )

        # Get the indices for the lower-triangular part of a matrix
        indices = torch.tril_indices(n, n, device=output.device)
        
        # Fill the lower-triangular part with the values from the input vector
        lower_triangular[:, indices[0], indices[1]] = output.view(output.size(0), -1)

        return lower_triangular