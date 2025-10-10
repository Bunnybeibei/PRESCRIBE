from typing import Tuple
import torch
from torch import nn
import src.distributions as D
from src.nn.flow import NormalizingFlow
from src.nn.output import Output
from src.nn.scaler import CertaintyBudget, EvidenceScaler


class PRESCRIBE(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        encoder: nn.Module,
        flow: NormalizingFlow,
        output: Output,
        num_perts: int,
        certainty_budget: CertaintyBudget = "normal",
        bound: float = 30.0,
    ):
        """
        Args:
            latent_dim: The dimension of the latent space to which the model's encoder maps.
            config: The model's intrinsic configuration.
            encoder: The model's (deep) encoder which maps input to a latent space.
            flow: The model's normalizing flow which yields the evidence of inputs based on their
                latent representations.
            output: The model's output head which maps each input's latent representation linearly
                to the parameters of the target distribution.
            certainty_budget: The scaling factor for the certainty budget that the normalizing
                flow can draw from.
        """
        super().__init__()

        self.encoder = encoder
        self.flow = flow
        self.output = output
        self.num_perts = num_perts
        self.scaler = EvidenceScaler(
            dim=output_dim, budget=certainty_budget, bound=bound
        )

    def forward(self, batch) -> Tuple[D.Posterior, torch.Tensor]:
        """
        Performs a Bayesian update over the target distribution for each input independently. The
        returned posterior distribution carries all information about the prediction.

        Args:
            x: The inputs that are first passed to the encoder.

        Returns:
            The posterior distribution for every input along with their log-probabilities. The
            same probabilities are returned from :meth:`log_prob`.
        """
        update, log_prob = self.posterior_update(batch)
        return self.output.prior.update(update), log_prob

    def posterior_update(self, batch) -> Tuple[D.PosteriorUpdate, torch.Tensor]:
        """
        Computes the posterior update over the target distribution for each input independently.

        Args:
            x: The inputs that are first passed to the encoder.

        Returns:
            The posterior update for every input and the true log-probabilities.
        """
        ############## Step 1 Encoder : Get z (batch_size, hidden_dim) ##############################
        z = self._encode(batch=batch)

        ############## Step 2: Calculate n: evidence (batch_size, ) #################################
        # log P(z|\mu,\kappa, \nu, L) = log \kappa = log 2\nu
        log_prob = self.flow.forward(z)

        # N_{H}\mathcal{P}(z|\mu_0, L, \nu)
        log_evidence = self.scaler.forward(log_prob)  # （batch_size,)

        ############## Step 3: Decoder \chi: Sufficient_statistics ###################################
        prediction = self.output.forward(z)  # (batch_size, output_dim)
        # \boldsymbol{\chi}=\binom{\mu_0}{\mu_0\mu^{T}_0+\frac{1}{\tilde\nu^{2}} L^{-T}L^{-1}}
        # (batch_size, gene_num, 1) (batch_size, gene_num, gene_num)
        sufficient_statistics = prediction.expected_sufficient_statistics()

        ############## Step 4: Bayesian Update #######################################################
        return D.PosteriorUpdate(sufficient_statistics, log_evidence), log_prob

    def log_prob(self, batch, track_encoder_gradients: bool = True) -> torch.Tensor:
        """
        Computes the (scaled) log-probability of observing the given inputs.

        Args:
            x: The inputs that are first passed to the encoder.
            track_encoder_gradients: Whether to track the gradients of the encoder.

        Returns:
            The per-input log-probability.
        """

        with torch.set_grad_enabled(self.training and track_encoder_gradients):
            # Mapping perturb condition to latent space
            z = self._encode(batch)  # (batch_size, gene_num, hidden_dim)

        log_prob = self.flow.forward(z)

        return log_prob

    def _encode(self, batch):
        x, pert, num_graphs = batch.x, batch.pert, batch.num_graphs
        x = x.reshape(num_graphs, -1)
        gene_ids = batch.gene_ids if hasattr(batch, "gene_ids") else None
        x_paddings = batch.x_paddings if hasattr(batch, "x_paddings") else None

        # Mapping perturb condition to latent space
        return self.encoder(
            x,
            pert=pert,
            num_graphs=num_graphs,
            gene_ids=gene_ids,
            value_labels=x_paddings,
        )  # (batch_size, gene_num, hidden_dim)