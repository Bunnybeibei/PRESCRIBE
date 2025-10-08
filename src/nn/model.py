from typing import Tuple

import torch
from torch import nn

import src.distributions as D
from src.nn.flow import NormalizingFlow
from src.nn.output import Output
from src.nn.scaler import CertaintyBudget, EvidenceScaler


class PRESCRIBE(nn.Module):
    """
    Implements the PRESCRIBE model for Bayesian inference by combining an encoder,
    a normalizing flow, and a predictive output head.

    Args:
        latent_dim: The dimension of the latent space.
        output_dim: The dimension of the model's output distribution.
        encoder: The neural network module that maps inputs to the latent space.
        flow: The normalizing flow that models the distribution of latent variables
              to compute evidence.
        output: The output head that maps latent variables to the parameters of
                the target distribution.
        num_perts: The number of perturbation types.
        certainty_budget: The scaling method for the evidence budget.
        bound: The upper bound for the evidence scaling.
    """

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
        Performs a full forward pass, computing the posterior distribution for the input.

        This method provides a complete prediction, encapsulating uncertainty.

        Args:
            batch: A data batch containing input features and metadata.

        Returns:
            A tuple containing:
            - The posterior distribution for each input.
            - The raw log-probability of the latent representation from the flow.
        """
        update, log_prob = self.posterior_update(batch)
        posterior = self.output.prior.update(update)
        return posterior, log_prob

    def posterior_update(self, batch) -> Tuple[D.PosteriorUpdate, torch.Tensor]:
        """
        Computes the components needed for a Bayesian update of the prior distribution.

        Args:
            batch: A data batch containing input features and metadata.

        Returns:
            A tuple containing:
            - The posterior update object with sufficient statistics and evidence.
            - The raw log-probability of the latent representation.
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
        Computes the log-probability of the input's latent representation under the flow.

        This is typically used as a component of the total loss function, allowing
        for flexible gradient management of the encoder.

        Args:
            batch: A data batch containing input features and metadata.
            track_encoder_gradients: If False, gradients will not be backpropagated
                                     through the encoder. This is useful for training
                                     the flow independently of the encoder.

        Returns:
            The per-input log-probability from the normalizing flow.
        """
        # Conditionally track gradients for the encoder.
        with torch.set_grad_enabled(self.training and track_encoder_gradients):
            z = self._encode(batch)

        # The flow's gradients are always computed, as this function's primary
        # purpose is to train the flow.
        log_prob = self.flow.forward(z)

        return log_prob

    def _encode(self, batch) -> torch.Tensor:
        """
        A helper method to preprocess the batch and pass it to the encoder.
        
        Args:
            batch: The input data batch.
            
        Returns:
            The latent representation of the input.
        """
        # Extract data from batch and reshape if necessary
        x, pert, num_graphs = batch.x, batch.pert, batch.num_graphs
        x = x.reshape(num_graphs, -1)

        # Handle optional batch attributes
        gene_ids = batch.gene_ids if hasattr(batch, "gene_ids") else None
        x_paddings = batch.x_paddings if hasattr(batch, "x_paddings") else None

        # Get latent representation from the encoder
        return self.encoder(
            x,
            pert=pert,
            num_graphs=num_graphs,
            gene_ids=gene_ids,
            value_labels=x_paddings,
        )