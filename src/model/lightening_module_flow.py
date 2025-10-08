from typing import Any, Dict, List, Tuple, Optional

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping
from torch import optim

from src.nn import PRESCRIBE
from src.nn.loss import ListMLELoss

# Define a type alias for a batch of data
Batch = Tuple[torch.Tensor, torch.Tensor]


class PositiveJudgeStopping(EarlyStopping):
    """
    A custom EarlyStopping callback that stops training if the log probability
    metric becomes positive, which can indicate model divergence.
    """
    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Checks the log probability at the end of each training batch."""
        # Dynamically construct the metric name using the module's stage
        metric_name = f"{pl_module.stage}_train/log_prob"
        current_log_prob = trainer.callback_metrics.get(metric_name)

        if current_log_prob is not None and current_log_prob > 0:
            print(f"Early stopping triggered at epoch {trainer.current_epoch}: {metric_name} > 0")
            self.stopped_epoch = trainer.current_epoch
            trainer.should_stop = True


class NaturalPosteriorNetworkFlowLightningModule(pl.LightningModule):
    """
    A LightningModule specifically for training the normalizing flow component
    of a PRESCRIBE model. The encoder weights are frozen during this process.
    """
    def __init__(
        self,
        model: PRESCRIBE,
        learning_rate: float = 1e-3,
        learning_rate_decay: bool = False,
        early_stopping: bool = True,
        stage: str = "warmup",
        log_prob_positive: bool = False,
    ):
        """
        Args:
            model: The PRESCRIBE model containing the flow to be trained.
            learning_rate: The learning rate for the Adam optimizer.
            learning_rate_decay: Whether to use a ReduceLROnPlateau learning rate scheduler.
            early_stopping: Whether to enable early stopping based on validation log probability.
            stage: A string identifier for the training stage (e.g., 'warmup'),
                   used for logging purposes.
            log_prob_positive: If True, enables a callback to stop training if the
                               log probability becomes positive.
        """
        super().__init__()
        self.save_hyperparameters(ignore=['model'])
        self.model = model
        self.rank_loss = ListMLELoss()

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configures the optimizer and an optional learning rate scheduler."""
        optimizer = optim.Adam(
            self.model.parameters(), lr=self.hparams.learning_rate, weight_decay=1e-5
        )
        config: Dict[str, Any] = {"optimizer": optimizer}

        if self.hparams.learning_rate_decay:
            # Note: This scheduler configuration depends on `self.trainer` being available,
            # which is typical in Lightning but couples the module to the Trainer's state.
            patience = self.trainer.max_epochs // 20 if self.trainer.max_epochs > 0 else 5
            config["lr_scheduler"] = {
                "scheduler": optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    factor=0.25,
                    patience=patience,
                    threshold=1e-3,
                    min_lr=1e-7,
                ),
                "monitor": f"{self.hparams.stage}_train/log_prob",
            }
        return config

    def configure_callbacks(self) -> List[pl.Callback]:
        """Configures callbacks for early stopping based on module settings."""
        callbacks: List[pl.Callback] = []

        if self.hparams.early_stopping:
            # Note: This callback configuration depends on `self.trainer` being available.
            patience = self.trainer.max_epochs // 10 if self.trainer.max_epochs > 0 else 10
            callbacks.append(
                EarlyStopping(
                    monitor=f"{self.hparams.stage}_val/log_prob",
                    min_delta=1e-2,
                    mode="max",
                    patience=patience,
                )
            )

        if self.hparams.log_prob_positive:
            callbacks.append(
                PositiveJudgeStopping(
                    monitor=f"{self.hparams.stage}_train/log_prob",
                    patience=3 # This patience is for the parent class, not used in our logic
                )
            )
            
        return callbacks

    def training_step(self, batch: Batch, _batch_idx: int) -> torch.Tensor:
        """
        Performs a single training step, focusing on maximizing the log probability
        from the normalizing flow.
        """
        # Calculate log probability from the flow, keeping the encoder frozen.
        log_prob = self.model.log_prob(batch=batch, track_encoder_gradients=False)
        self.log(f"{self.hparams.stage}_train/log_prob", log_prob.mean(), prog_bar=True)

        # The loss aims to maximize the log probability (minimize its negative)
        # and includes a ranking loss as a regularizer.
        nll_loss = -torch.mean(log_prob)
        rank_loss = self.rank_loss(scores=log_prob, relevance=batch.y_n)
        
        return nll_loss + rank_loss

    def validation_step(self, batch: Batch, _batch_idx: int) -> None:
        """Performs a single validation step to monitor the flow's log probability."""
        log_prob = self.model.log_prob(batch=batch, track_encoder_gradients=False)
        self.log(f"{self.hparams.stage}_val/log_prob", log_prob.mean(), prog_bar=True)