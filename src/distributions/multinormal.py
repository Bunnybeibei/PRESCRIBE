import math
import torch
import numpy as np
import scipy.stats as st
from src.utils import chunk_squeeze_last, split_sufficient_statics
from ._base import (
    ConjugatePrior,
    Likelihood,
    Posterior,
    PosteriorPredictive,
    PosteriorUpdate,
)
from torch.distributions import Wishart
from torch.distributions.wishart import _mvdigamma
from torch.distributions import multivariate_normal
from torch.distributions.multivariate_normal import _batch_mahalanobis
from typing import Optional, Union

_log_2 = math.log(2)


class MyMultivariateNormal(multivariate_normal.MultivariateNormal):
    def __init__(
        self,
        loc,
        covariance_matrix=None,
        precision_matrix=None,
        scale_tril=None,
        validate_args=None,
    ):
        super(MyMultivariateNormal, self).__init__(
            loc, covariance_matrix, precision_matrix, scale_tril, validate_args
        )

    def calculate_diff(self, value):
        if self._validate_args:
            self._validate_sample(value)
        diff = value - self.loc
        M = _batch_mahalanobis(self._unbroadcasted_scale_tril, diff)
        return M


class StudentT(PosteriorPredictive):
    """
    Student's t-distribution as the posterior predictive of the Normal likelihood.
    """

    def __init__(self, df: torch.Tensor, loc: torch.Tensor, precision: torch.Tensor):
        self.df = df
        self.loc = loc
        self.precision = precision

    def mean(self) -> torch.Tensor:
        return self.loc

    def uncertainty(self) -> torch.Tensor:
        lbeta = (
            torch.lgamma(0.5 * self.df)
            + math.lgamma(0.5)
            - torch.lgamma(0.5 * (self.df + 1))
        )
        dfp1 = 0.5 * (self.df + 1)

        t1 = 0.5 * self.df.log() + lbeta - 0.5 * self.precision.log()
        t2 = dfp1 * (torch.digamma(dfp1) - torch.digamma(0.5 * self.df))
        return t1 + t2

    def symmetric_confidence_level(self, data: torch.Tensor) -> torch.Tensor:
        assert (
            not torch.is_grad_enabled()
        ), "The confidence level cannot currently track the gradient."

        probs_numpy = st.t.cdf(  # type: ignore
            data.cpu().numpy(),
            df=self.df.cpu().numpy(),
            loc=self.loc.cpu().numpy(),
            scale=self.precision.reciprocal().sqrt().cpu().numpy(),
        )
        probs = torch.from_numpy(probs_numpy).to(data.device)
        return 2 * (probs - 0.5).abs()


# def _mvdigamma(x: torch.Tensor, p: int) -> torch.Tensor:
#     assert x.gt((p - 1) / 2).all(), "Wrong domain for multivariate digamma function."
#     return torch.digamma(
#         x.unsqueeze(-1)
#         - torch.arange(p, dtype=x.dtype, device=x.device).div(2).expand(x.shape + (-1,))
#     ).sum(-1)


def stable_approx_digamma(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x)


def stable_approx_x_diagamma(x: torch.Tensor) -> torch.Tensor:
    return x * torch.log(x) - 1 / 2


def stable_approx_multigamma(x: torch.Tensor, p: int) -> torch.Tensor:
    return (p * (p - 1) / 4) * math.log(math.pi) + torch.sum(
        torch.stack([stable_approx_digamma(x + 1 - j / 2) for j in range(1, p + 1)])
    )


class InverseWishart(Wishart):
    def __init__(
        self,
        df: Union[torch.Tensor],
        covariance_matrix: Optional[torch.Tensor] = None,
        precision_matrix: Optional[torch.Tensor] = None,
        scale_tril: Optional[torch.Tensor] = None,
        validate_args=None,
        batch_size: int = None,
        prior_evidence: torch.Tensor = None,
    ):
        super(InverseWishart, self).__init__(
            df, covariance_matrix, precision_matrix, scale_tril, validate_args
        )
        self.batch_size = batch_size
        self.prior_evidence = prior_evidence

    def entropy(self):
        """
         &-\frac{N+1}{2} \ln |2\tilde\nu\boldsymbol{L}_{x_{i}}\boldsymbol{L}^{T}_{x_{i}}| +\ln \Gamma_N\left(\frac{\tilde\nu_{x_{i}}}{2}\right)\nonumber\\
        &-\frac{\tilde\nu_{x_{i}}+N+1}{2} \psi_N\left(\frac{\tilde\nu_{x_{i}}}{2}\right)+\frac{\tilde\nu_{x_{i}} N}{2}
        """
        nu = self.df  # has shape (batch_shape)
        N = self._event_shape[-1]  # has singleton shape

        # Item 1
        item1 = (N + 1) * self._unbroadcasted_scale_tril.diagonal(
            dim1=-2, dim2=-1
        ).log().sum(-1)

        # Item 2
        item2 = -(N + 1) * N * math.log(2) / 2

        # Item 3
        if nu.gt(1e4).any():
            item3 = stable_approx_multigamma(nu / 2, N)
        else:
            item3 = torch.mvlgamma(nu, p=N)

        # Item 4
        if nu.gt(1e4).any():
            item4 = (
                -(nu + N + 1)
                / 2
                * torch.sum(
                    torch.stack(
                        [
                            stable_approx_digamma((nu - N + j) / 2)
                            for j in range(1, 1 + N)
                        ]
                    )
                )
            )
        else:
            item4 = -(nu + N + 1) / 2 * _mvdigamma(x=nu, p=N)

        # Item 5
        item5 = (nu * N) / 2

        return item1 + item2 + item3 + item4 + item5


def cov_to_scale_tril(P):
    # Ref: https://nbviewer.jupyter.org/gist/fehiepsi/5ef8e09e61604f10607380467eb82006#Precision-to-scale_tril
    Lf = torch.linalg.cholesky(torch.flip(P, (-2, -1)))
    L_inv = torch.transpose(torch.flip(Lf, (-2, -1)), -2, -1)
    Id = torch.eye(P.shape[-1], dtype=P.dtype, device=P.device)
    L = torch.linalg.solve_triangular(L_inv, Id, upper=False)
    return L


def invert_lower_triangular(L, if_transpose=True, upper=False):
    """
    Inverts a lower triangular matrix L using PyTorch's triangular solver.

    Args:
        L (torch.Tensor): A lower triangular matrix of shape (n, n).

    Returns:
        tuple: A tuple containing:
            - The inverse of L.
            - The transpose of the inverse of L.
    """
    bs = L.size(0)  # Get batch size
    n = L.size(1)  # Get size of the matrix
    # Create an identity matrix as the right-hand side for inversion
    identity = (
        torch.eye(n, device=L.device, dtype=L.dtype).unsqueeze(0).expand(bs, -1, -1)
    )
    # Generate a diagnal matrix with the diagonal elements of L
    # diagnal_matric = torch.diag_embed(L.diagonal(dim1=-2, dim2=-1))

    L_inv = torch.linalg.solve_triangular(L, identity, upper=upper)

    if if_transpose:
        L_inv_t = torch.linalg.solve_triangular(
            L.transpose(1, 2), identity, upper=True if upper == False else False
        )
        return L_inv, L_inv_t

    return L_inv


class NormalWishartPrior(ConjugatePrior):
    """
    Normal gamma distribution as the conjugate prior of the Normal likelihood.
    """

    def __init__(
        self,
        evidence: float,
        N: int,
        mean: float = 0.0,
        use_prior: bool = False,
        data_name: str = None,
    ):
        """
        Args:
            mean: The expected mean of the outputs.
            scale: The expected scale of the outputs.
            evidence: The certainty for the expectationon mean and scale.
        """
        # \boldsymbol{\chi}_{x_{i}} =\binom{\chi_1}{\chi_2}=
        # \binom{\boldsymbol{\mu}_{0x_{i}}}{\boldsymbol{\mu}_{0x_{i}}
        # \boldsymbol{\mu}_{0x_{i}}^{T} + \frac{1}{\tilde{\nu}_{x_{i}}^{2}} \boldsymbol{L}_{x_{i}}^{-T} \boldsymbol{L}_{x_{i}}^{-1}}
        if not use_prior:
            chi_1 = torch.tensor([mean for _ in range(N)]).unsqueeze(1)
            # scale_matrix = torch.zeros((N, N))
            scale_matrix = torch.eye(N)
        else:
            chi_1 = (
                torch.from_numpy(np.load(f"/mnt/sdb/BEI_DATA/{data_name}/data_pyg/mean.npy"))
                .unsqueeze(1)
                .float()
                .cuda(0)
            )
            scale_matrix = (
                torch.from_numpy(np.load(f"/mnt/sdb/BEI_DATA/{data_name}/data_pyg/cov.npy"))
                .float()
                .cuda(0)
            )
        chi_2 = scale_matrix + chi_1 @ chi_1.transpose(0, 1)

        super().__init__(torch.cat([chi_1, chi_2], dim=-1), torch.as_tensor(evidence))

        self.N = chi_1.shape[0]

    def update(
        self,
        update: PosteriorUpdate,
    ) -> Posterior:
        prior_z1, prior_z2 = split_sufficient_statics(
            self.sufficient_statistics
        )  # (batch_size, output_dim, 1), (batch_size, output_dim, output_dim)

        # \boldsymbol{\chi}=\binom{\mu_0}{\mu_0\mu^{T}_0+\frac{1}{\tilde\nu^{2}} L^{-T}L^{-1}}
        z1, z2 = split_sufficient_statics(update.sufficient_statistics)
        # (batch_size, output_dim, 1), (batch_size, output_dim, output_dim)

        prior_evidence = self.evidence  # () value # 1
        # evidence --> 0, totally trust the prior
        # the larger the evidence, the more trust the prediction
        # When evidence very small, for example log_posterior_evidence = -30, than evidence = 1e-30 \approx 0, than evidence_proportion --> 0, posterior_evidence -->self.N
        # When evidence very large, for example log_posterior_evidence = 30, than evidence = 1e30 \approx inf, than evidence_proportion --> 1, posterior_evidence -->2*self.N
        evidence = update.log_evidence.exp()  # (0, +inf)  # 1
        # Dilemma, too high cause undistinguiable and numerical unstable
        # Too low cannot dominant the prior
        prior_proportion = prior_evidence / (prior_evidence + evidence)
        evidence_proportion = 1 - prior_proportion

        posterior_evidence = self.N * evidence_proportion + self.N  # (N, 2N)

        # Update \chi_1 = \mu_0
        posterior_z1 = (
            z1 * evidence_proportion[:, None, None]
            + prior_z1[None, :, :] * prior_proportion[:, None, None]
        )  # (batch_size, N, 1)

        posterior_z2 = (
            z2 * evidence_proportion[:, None, None]
            + prior_z2[None, :, :] * prior_proportion[:, None, None]
        )  # (batch_size, N, N)

        mu = posterior_z1
        nu = posterior_evidence
        kappa = 2 * nu
        L = cov_to_scale_tril(
            (posterior_z2 - posterior_z1 @ posterior_z1.transpose(1, 2))
            * (nu[:, None, None] ** 2)
        )  # \chi_1*\chi_1^T + \frac{1}{nu ** 2} * L^{-T}L^{-1} = \chi_2

        return NormalWishart(mu, kappa, L, nu)


class NormalWishart(Posterior):
    """
    Normal wishart distribution as the posterior of the Multivariate Normal likelihood.
    """

    def __init__(
        self,
        mu: torch.Tensor,
        kappa: torch.Tensor,
        L: torch.Tensor,
        nu: torch.Tensor,
    ):
        self.kappa = kappa
        self.nu = nu
        self.N = mu.size(1)
        self.L = L

        precision = nu[:, None, None] ** 2 * L @ L.transpose(1, 2)

        self.target_d = MyMultivariateNormal(
            loc=mu.squeeze(dim=-1), precision_matrix=precision
        )

    def expected_log_likelihood(self, data: torch.Tensor) -> torch.Tensor:
        """
        -\frac{N}{2}\ln(2\pi) +\frac{1}{2}\left(\ln |2\tilde\nu_{x_{i}}\boldsymbol{L}_{x_{i}}\boldsymbol{L}^{T}_{x_{i}}|+\psi_{N}\left(\frac{\tilde\nu_{x_{i}}}{2}\right)\right)
        -\frac{1}{2}  \left(\left(\boldsymbol{\hat{y}}_{x_{i}}-\boldsymbol{\mu}_{0x_{i}}\right)\left(\boldsymbol{\hat{y}}_{x_{i}}
        -\boldsymbol{\mu}_{0x_{i}}\right)^T\tilde\nu_{x_{i}}^{2}\boldsymbol{L}_{x_{i}}\boldsymbol{L}^{T}_{x_{i}} + \frac{\boldsymbol{I}}{2\tilde\nu}_{x_{i}}\right)
        """
        # Item 1:
        item1 = -0.5 * self.N * math.log(2 * math.pi)

        # Item 2:
        # Item 21 is logdet of the precision matrix
        item21 = torch.logdet(
            2 * self.nu[:, None, None] * self.L @ self.L.transpose(1, 2)
        )
        # Item 22 is the digamma function
        # If any item of self.nu_tiled is greater than 10^4, use log(self.nu_tiled) instead of diagamma
        if self.nu.gt(1e4).any():
            item22 = torch.sum(
                torch.cat(
                    [
                        stable_approx_digamma((self.nu - i + 1) * 0.5).unsqueeze(dim=1)
                        for i in range(1, self.N + 1)
                    ],
                    dim=1,
                ),
                dim=-1,
            )
        else:
            item22 = _mvdigamma(x=self.nu * 0.5, p=self.N)
        item2 = 0.5 * (item21 + item22)

        # (y - mu) @ precision @ (y - mu)
        item3 = -0.5 * self.target_d.calculate_diff(data)

        # Item 4
        item4 = -0.5 * self.kappa.reciprocal()

        return item1 + item2 + item3 + item4

    def entropy(self) -> torch.Tensor:
        # Item 1
        item1 = (
            -0.5
            * (self.N + 1)
            * torch.logdet(2 * self.nu[:, None, None] * self.L @ self.L.transpose(1, 2))
        )

        # Item 2
        if self.nu.gt(1e4).any():
            item2 = stable_approx_multigamma(self.nu * 0.5, self.N)
        else:
            item2 = torch.mvlgamma(self.nu * 0.5, p=self.N)

        # Item 4
        if self.nu.gt(1e4).any():
            item3 = (
                -(self.nu + self.N + 1)
                / 2
                * torch.sum(
                    torch.stack(
                        [
                            stable_approx_digamma((self.nu - self.N + j) * 0.5)
                            for j in range(1, 1 + self.N)
                        ],
                        dim=1,
                    ),
                    dim=1,
                )
            )
        else:
            item3 = -(self.nu + self.N + 1) / 2 * _mvdigamma(x=self.nu * 0.5, p=self.N)

        # Item 5
        item4 = (self.nu * self.N) / 2

        return item1 + item2 + item3 + item4

    def maximum_a_posteriori(self) -> Likelihood:
        return self.target_d

    def posterior_predictive(self) -> PosteriorPredictive:
        pass


class MultivariateNormal(Likelihood):
    """
    Multivariate normal distribution for modeling continuous data.
    """

    def __init__(
        self,
        loc: torch.Tensor,
        precision: torch.Tensor = None,
        scale_tril_p: torch.Tensor = None,
    ):

        loc = loc.float()  # (batch_size, output_dim)
        self.N = loc.shape[1]

        if precision is None:
            assert (
                scale_tril_p is not None
            ), "Either precision or scale_tril must be provided"
            precision = scale_tril_p @ scale_tril_p.transpose(1, 2)

        self.mutinormal = [
            MyMultivariateNormal(loc=loc[b], precision_matrix=precision[b])
            for b in range(loc.size(0))
        ]

    def mean(self) -> torch.Tensor:
        """
        Returns the mean of the distribution.

        Returns:
            torch.Tensor: The mean vector of the multivariate normal distribution.
        """
        return torch.cat(
            [
                self.mutinormal[b].loc.unsqueeze(dim=0)
                for b in range(len(self.mutinormal))
            ],
            dim=0,
        )  # Return the location (mean)

    def uncertainty(self) -> torch.Tensor:
        """
        Calculates and returns the uncertainty (entropy) of the distribution.

        Returns:
            torch.Tensor: The uncertainty measure based on the precision matrix.
        """
        # Calculate entropy using the formula for multivariate Gaussian
        # \mathbb{H}[\mathbb{N} (\boldsymbol{\mu}, \boldsymbol\Sigma)]=\frac{N}{2} \ln (2 \pi)+\frac{1}{2} \ln \left|\boldsymbol{\Sigma}\right|
        return torch.stack(
            [self.mutinormal[b].entropy() for b in range(len(self.mutinormal))]
        )

    def expected_sufficient_statistics(self) -> torch.Tensor:
        """
        Computes expected sufficient statistics for the multivariate normal distribution.

        Returns:
                - The mean vector.
                - The covariance matrix derived from sufficient statistics.
        """

        # Calculate expected sufficient statistics based on mean and covariance
        chi_1 = self.mean().unsqueeze(dim=-1)
        chi_2 = chi_1 @ chi_1.transpose(1, 2) + torch.cat(
            [
                self.mutinormal[b].covariance_matrix.unsqueeze(dim=0)
                for b in range(len(self.mutinormal))
            ],
            dim=0,
        )
        return torch.cat(
            [
                chi_1,
                chi_2,
            ],
            dim=-1,
        )
