from typing import Literal, Tuple, Optional
import torch
from torch import nn
from src.distributions import Posterior

# Defines the type for reduction options
Reduction = Literal["mean", "sum", "none"]


class ListMLELoss(nn.Module):
    """
    Implements the Listwise Maximum Likelihood Estimation (ListMLE) loss.

    This loss is commonly used in learning-to-rank tasks. It works by finding
    the probability of the ground-truth permutation of items based on their
    predicted scores. The model is trained to maximize this probability.
    """
    def __init__(self):
        super().__init__()

    def forward(self, scores: torch.Tensor, relevance: torch.Tensor) -> torch.Tensor:
        """
        Calculates the ListMLE loss for a single list of items.

        Args:
            scores: A 1D tensor of predicted scores for each item in the list.
            relevance: A 1D tensor of ground-truth relevance labels for each item.

        Returns:
            The computed loss, averaged over the number of items in the list.
        """
        # Sort scores based on the descending order of ground-truth relevance
        sorted_indices = torch.argsort(relevance, descending=True)
        sorted_scores = scores[sorted_indices]
        
        # The loss is the negative log-likelihood of the ground-truth permutation.
        # This is calculated as the negative sum of the log-softmax of the sorted scores.
        # log_softmax(y) = y - log(sum(exp(y)))
        # -sum(log_softmax(y)) maximizes the probability of the top-ranked item being highest,
        # the second-ranked item being second-highest among the rest, and so on.
        loss = -torch.sum(torch.log_softmax(sorted_scores, dim=0))
        
        # Return the loss averaged by the number of items.
        return loss / scores.size(0)


class BayesianLoss(nn.Module):
    """
    Computes an uncertainty-aware loss based on a posterior distribution.

    The loss is formulated as the negative log-likelihood of the target data,
    regularized by the entropy of the posterior distribution. This is analogous
    to maximizing the Evidence Lower Bound (ELBO) in variational inference.
    Loss = -E[log P(y_true|θ)] + λ * H(P(θ|D))
    where the first term is NLL and the second is the entropy regularizer.
    """

    def __init__(self, entropy_weight: float = 0.0, reduction: Reduction = "mean"):
        """
        Args:
            entropy_weight: The weight (λ) for the entropy regularizer. A higher
                            weight encourages a more uncertain (higher entropy) posterior.
            reduction: The reduction method to apply to the final loss: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.entropy_weight = entropy_weight
        self.reduction = reduction

    def forward(
        self,
        y_pred: Posterior,
        y_true: torch.Tensor,
        train_mask: Optional[torch.Tensor] = None,
        mae_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes the Bayesian loss for a given prediction and target.

        Args:
            y_pred: The posterior distribution predicted by the model.
            y_true: The ground-truth target values.
            train_mask: An optional boolean tensor to select which elements to include in the loss calculation.
            mae_weight: An optional tensor to apply element-wise weights to the entropy term.

        Returns:
            A tuple containing three tensors:
            - The final computed loss (potentially reduced).
            - The negative log-likelihood component of the loss.
            - The entropy component of the loss.
        """
        # Calculate the two main components of the loss
        nll = -y_pred.expected_log_likelihood(y_true)
        entropy = y_pred.entropy()

        # Combine NLL and entropy to get the final loss
        if mae_weight is not None:
            loss = nll - self.entropy_weight * mae_weight * entropy
        else:
            loss = nll - self.entropy_weight * entropy

        # Apply mask if provided to filter elements
        if train_mask is not None:
            loss = loss[train_mask]
            nll = nll[train_mask]
            entropy = entropy[train_mask]

        # Apply reduction to the final loss value
        if self.reduction == "mean":
            return loss.mean(), nll.mean(), entropy.mean()
        elif self.reduction == "sum":
            return loss.sum(), nll.mean(), entropy.mean()
        else: # self.reduction == "none"
            return loss, nll, entropy