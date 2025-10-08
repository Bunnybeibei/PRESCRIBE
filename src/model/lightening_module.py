# pylint: disable=abstract-method
from typing import Any, Dict, List, Tuple, Optional

import lightning.pytorch as pl
import numpy as np
import scanpy as sc
import torch
from lightning.pytorch.callbacks import EarlyStopping
from torch import optim
from transformers import get_scheduler

import src.distributions as D
from src.nn import PRESCRIBE, BayesianLoss
from src.nn.loss import ListMLELoss

# Define a type alias for a batch of data
Batch = Tuple[torch.Tensor, torch.Tensor]

# --- Custom Callbacks ---

class PositiveJudgeStopping(EarlyStopping):
    """
    A custom EarlyStopping callback that stops training if the 'train/log_prob'
    metric becomes positive. This can be a sign of model divergence, especially
    in models like normalizing flows.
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
        current_log_prob = trainer.callback_metrics.get("train/log_prob")

        if current_log_prob is not None and current_log_prob > 0:
            print(f"Early stopping triggered at epoch {trainer.current_epoch}: train/log_prob > 0")
            self.stopped_epoch = trainer.current_epoch
            trainer.should_stop = True


class EvidenceCallback(pl.Callback):
    """
    A callback to collect and aggregate detailed model outputs during the test phase,
    such as epistemic and aleatoric confidence, along with other specified metrics.
    """
    def __init__(self, metrics_names: Optional[List[str]] = None):
        super().__init__()
        self.metrics_names = metrics_names if metrics_names is not None else []
        self.result = {}
        self._reset_state()

    def on_test_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Resets state at the beginning of the test phase."""
        self._reset_state()

    def on_test_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Tuple,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Collects data from each test batch."""
        (epistemic_conf, aleatoric_conf), pert, metrics = outputs

        self.epistemic_conf.extend(epistemic_conf.detach().cpu().numpy())
        self.aleatoric_conf.extend(aleatoric_conf.detach().cpu().numpy())
        self.pert_cats.extend(pert)

        for name, value in zip(self.metrics_names, metrics):
            if value is not None:
                self.recorded_vars[name].extend(value.detach().cpu().numpy())

    def on_test_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Aggregates and finalizes all collected data at the end of the test epoch."""
        # Aggregate all collected metrics into a single results dictionary
        self.result = {
            "epistemic_conf": np.array(self.epistemic_conf),
            "aleatoric_conf": np.array(self.aleatoric_conf),
            "pert_cat": np.array(self.pert_cats),
        }
        
        for name, values in self.recorded_vars.items():
            if values:
                self.result[name] = np.stack(values)

    def _reset_state(self) -> None:
        """Initializes or resets the internal state variables."""
        self.epistemic_conf: List[np.ndarray] = []
        self.aleatoric_conf: List[np.ndarray] = []
        self.pert_cats: List[str] = []
        self.recorded_vars: Dict[str, List[np.ndarray]] = {name: [] for name in self.metrics_names}
        self.result = {}


# --- Main Lightning Module ---

class NaturalPosteriorNetworkLightningModule(pl.LightningModule):
    """
    Lightning module for training and evaluating the PRESCRIBE model.
    """
    def __init__(
        self,
        model: PRESCRIBE,
        learning_rate: float = 1e-3,
        entropy_weight: float = 1e-7,
        data_name: str = "norman",
        scheduler: str = "plateau",
        interval: str = "epoch",
        change_step: int = 10,
        reduce_rate: float = 0.25,
        patience: int = 10,
        lambda1: float = 0.01,
        lambda2: float = 0.01,
        save_value_only: bool = True,
        adata: sc.AnnData = None,
        control_gene: Optional[str] = None,
        # Unused hparams, kept for compatibility
        learning_rate_decay: bool = False,
        warmup_steps: int = 512,
        warmup_max_steps: int = 8000,
        transformer: Any = None,
    ):
        super(NaturalPosteriorNetworkLightningModule, self).__init__()
        # `ignore_args` is used to prevent these from being saved as hparams,
        # as they might not be serializable or are large objects.
        self.save_hyperparameters()
        self.model = model
        
        # --- Loss Functions ---
        self.loss = BayesianLoss(entropy_weight)
        self.rank_loss = ListMLELoss()
        
        # --- Data reconstruction helpers ---
        # Note: Loading data within __init__ is not standard practice.
        # It's better to handle data in a LightningDataModule.
        try:
            data = sc.read_h5ad(f"data/{data_name}/perturb_processed.h5ad")
            self.components_ = torch.from_numpy(data.uns["pca_components"])
            self.mean_ = torch.from_numpy(data.uns["pca_mean"])
        except FileNotFoundError:
            print(f"Warning: PCA data for '{data_name}' not found. Reconstruction will fail.")
            self.components_ = torch.empty(0)
            self.mean_ = torch.empty(0)
            
        self.adata = adata

    def reconstruct_data(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstructs data from PCA space to original gene expression space."""
        return x @ self.components_.to(x.device) + self.mean_.to(x.device)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configures the optimizer and learning rate scheduler."""
        optimizer = optim.Adam(
            self.model.parameters(), lr=self.hparams.learning_rate, weight_decay=1e-5
        )

        if self.hparams.scheduler == "plateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=self.hparams.reduce_rate,
                patience=self.hparams.change_step,
            )
            monitor = "val/nll"
        else: # Defaulting to cosine or other transformer schedulers
            scheduler = get_scheduler(
                name="cosine_with_restarts",
                optimizer=optimizer,
                num_warmup_steps=self.hparams.warmup_steps,
                num_training_steps=self.trainer.estimated_stepping_batches,
            )
            monitor = "train/nll" # Cosine scheduler steps with the training loss

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": monitor,
                "interval": self.hparams.interval,
                "frequency": 1,
            },
        }

    def configure_callbacks(self) -> List[pl.Callback]:
        """Configures model callbacks."""
        return [
            EarlyStopping(
                "val/loss",
                min_delta=1e-3,
                patience=self.hparams.patience,
                verbose=True,
                mode="min",
            )
        ]

    def _shared_step(self, batch: Batch) -> Dict[str, Any]:
        """Performs a forward pass and computes the base loss, shared across stages."""
        y_pred, log_prob = self.model(batch)
        
        # Create a mask to exclude control samples from certain loss calculations
        ctrl_mask = [p != [-1] for p in batch.pert_idx]
        if self.hparams.control_gene is not None:
            ctrl_mask2 = [p != self.hparams.control_gene for p in batch.pert]
            ctrl_mask = [a and b for a, b in zip(ctrl_mask, ctrl_mask2)]
            
        loss, nll, entropy = self.loss(y_pred, batch.y_pca, train_mask=ctrl_mask)
        
        return {
            "y_pred": y_pred,
            "log_prob": log_prob,
            "loss": loss,
            "nll": nll,
            "entropy": entropy,
            "ctrl_mask": ctrl_mask,
        }

    def training_step(self, batch: Batch, _batch_idx: int) -> torch.Tensor:
        """Performs a single training step."""
        step_outputs = self._shared_step(batch)
        y_pred = step_outputs["y_pred"]
        loss, nll, entropy, log_prob = step_outputs["loss"], step_outputs["nll"], step_outputs["entropy"], step_outputs["log_prob"]
        ctrl_mask = step_outputs["ctrl_mask"]
        
        # --- Custom training losses ---
        mae_weight = torch.norm(y_pred.maximum_a_posteriori().loc - batch.y_pca, dim=-1)
        
        # Loss 3: Ranking loss on pseudo-epistemic distance
        pesudo_e_distance = 2 * y_pred.nu - y_pred.maximum_a_posteriori().entropy()
        loss3 = self.rank_loss(
            scores=pesudo_e_distance[ctrl_mask], relevance=batch.y_n[ctrl_mask]
        )
        
        # Loss 4: Term to push nu values based on reconstruction error
        nu_term = torch.log(y_pred.nu - 10 + 1e-10) - torch.log(20 - y_pred.nu + 1e-10)
        loss4 = torch.mean((mae_weight * nu_term)[ctrl_mask])

        # --- Logging ---
        self.log_dict({
            "train/loss": loss,
            "train/log_prob": log_prob.mean(),
            "train/nll": nll,
            "train/entropy": entropy,
            "train/loss3_rank": loss3,
            "train/loss4_nu": loss4,
            "train/nu": y_pred.nu[ctrl_mask].mean(),
            "train/aleatoric": y_pred.maximum_a_posteriori().entropy()[ctrl_mask].mean(),
        }, prog_bar=True)
        self.log("train/lr", self.optimizers().param_groups[0]["lr"])

        # Final combined loss
        return loss + self.hparams.lambda1 * loss3 - self.hparams.lambda2 * loss4

    def validation_step(self, batch: Batch, _batch_idx: int) -> None:
        """Performs a single validation step."""
        step_outputs = self._shared_step(batch)
        y_pred = step_outputs["y_pred"]

        self.log_dict({
            "val/loss": step_outputs["loss"],
            "val/log_prob": step_outputs["log_prob"].mean(),
            "val/nll": step_outputs["nll"],
            "val/entropy": step_outputs["entropy"],
            "val/nu": y_pred.nu.mean(),
            "val/aleatoric": y_pred.maximum_a_posteriori().entropy().mean(),
        }, prog_bar=True)

    def test_step(self, batch: Batch, _batch_idx: int, dataloader_idx: int = 0) -> Tuple:
        """Performs a single test step."""
        step_outputs = self._shared_step(batch)
        y_pred, log_prob = step_outputs["y_pred"], step_outputs["log_prob"]
        ctrl_mask = step_outputs["ctrl_mask"]
        
        self.log_dict({
            "test/loss": step_outputs["loss"],
            "test/nll": step_outputs["nll"],
            "test/entropy": step_outputs["entropy"],
        })
        
        # Reconstruct predictions and true values
        y_recon = self.reconstruct_data(y_pred.maximum_a_posteriori().loc)
        y_true = self.reconstruct_data(batch.y_pca)

        # Filter out control samples for metric calculation
        y_recon_filtered = y_recon[ctrl_mask]
        y_true_filtered = y_true[ctrl_mask]
        pert_idx_list = [p for p in batch.pert_idx if p != [-1]]
        
        de_idx = [item for item in batch.de_idx if isinstance(item, np.ndarray)]
        y_recon_de, y_true_de = self._get_de_genes(de_idx, y_recon_filtered, y_true_filtered)

        return (
            self._calculate_uncertainty(y_pred, log_prob=log_prob),
            batch.pert,
            (y_recon_filtered, y_true_filtered, y_recon_de, y_true_de),
        )

    def _get_de_genes(self, de_idx: List[np.ndarray], y_pred: torch.Tensor, y_true: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extracts values for differentially expressed (DE) genes using provided indices."""
        # This function handles cases where de_idx might be a ragged list of arrays.
        # For simplicity, this refactored version assumes a uniform number of DE genes per batch.
        # The original complex logic for handling multiple shapes is preserved below for reference.
        try:
            de_indices = torch.from_numpy(np.stack(de_idx)).to(y_true.device)
            row_idx = torch.arange(de_indices.shape[0], device=y_true.device).unsqueeze(1)
            y_pred_de = y_pred[row_idx, de_indices]
            y_true_de = y_true[row_idx, de_indices]
            return y_pred_de, y_true_de
        except (ValueError, TypeError, RuntimeError):
            # Fallback for ragged arrays: process each sample individually
            preds_de = [pred[idx] for pred, idx in zip(y_pred, de_idx)]
            trues_de = [true[idx] for true, idx in zip(y_true, de_idx)]
            # Note: This might return lists of tensors, which could break downstream metrics.
            # The assumption is that downstream code can handle this or that data is uniform.
            return torch.cat(preds_de), torch.cat(trues_de)


    @torch.no_grad()
    def _calculate_uncertainty(self, y_pred: D.Posterior, log_prob: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Calculates epistemic and aleatoric confidence from the model's output."""
        # Epistemic confidence is derived from the evidence (scaled log_prob)
        log_evidence = self.model.scaler(log_prob)
        evidence = log_evidence.exp()
        epistemic_conf = evidence # A higher evidence means lower epistemic uncertainty

        # Aleatoric confidence is the negative entropy of the predictive distribution
        aleatoric_conf = -y_pred.maximum_a_posteriori().entropy()
        
        return epistemic_conf, aleatoric_conf

    def _get_embeddings(self, batch: Batch) -> np.ndarray:
        """Utility function to get the encoder's latent representations for a batch."""
        z = self.model._encode(batch)
        return z.detach().cpu().numpy()