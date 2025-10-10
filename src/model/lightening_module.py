from typing import Any, cast, Dict, List, Tuple
import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping
from transformers import get_scheduler
from torch import optim
import src.distributions as D
from src.nn import BayesianLoss, PRESCRIBE
import numpy as np
from src.nn.loss import ListMLELoss
import scanpy as sc
import pandas as pd

Batch = Tuple[torch.Tensor, torch.Tensor]


class PositiveJudgeStopping(EarlyStopping):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        current_log_prob = trainer.callback_metrics.get("train/log_prob", None)

        if current_log_prob is not None and current_log_prob > 0:
            print("Early stopping triggered: train/log_prob > 0")
            self.stopped_epoch = trainer.current_epoch
            trainer.should_stop = True


class EvidenceCallback(pl.Callback):
    def __init__(self, metrics_names: List = []):
        super(EvidenceCallback, self).__init__()
        self.metrics_names = metrics_names
        self.recorded_vars = {name: [] for name in self.metrics_names}
        self.result = {}
        self._init_params()

    def on_test_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx: int = 0,
    ):
        (epistemic_conf, aleatoric_conf), pert, metrics = outputs

        self.epistemic_conf.extend(epistemic_conf.detach().cpu().numpy())
        self.aleatoric_conf.extend(aleatoric_conf.detach().cpu().numpy())
        self.pert_idxes.extend([gene for gene in pert])

        if len(self.metrics_names) > 0:
            for name, value in zip(self.metrics_names, metrics):
                if value is not None:
                    self.recorded_vars[name].extend(value.detach().cpu().numpy())

    def on_test_epoch_end(self, trainer, pl_module):

        self.epistemic_conf = torch.Tensor(self.epistemic_conf)
        self.aleatoric_conf = torch.Tensor(self.aleatoric_conf)
        if len(self.metrics_names) > 0:
            for name in self.metrics_names:
                self.recorded_vars[name] = torch.from_numpy(
                    np.stack(self.recorded_vars[name])
                )

        self.result["pert_cat"] = np.array(self.pert_idxes)
        # Combine self.result and self.recorded_vars
        self.result.update(self.recorded_vars)
        self.result["epistemic_conf"] = self.epistemic_conf
        self.result["aleatoric_conf"] = self.aleatoric_conf
        # Change item to numpy
        for key in self.result:
            if isinstance(self.result[key], torch.Tensor):
                self.result[key] = self.result[key].cpu().numpy()

    def _init_params(self):
        self.epistemic_conf = []
        self.aleatoric_conf = []
        self.pert_idxes = []
        self.unc_results_test = {}
        self.result = {}
        self.recorded_vars = {name: [] for name in self.metrics_names}


class NaturalPosteriorNetworkLightningModule(pl.LightningModule):
    """
    Lightning module for training and evaluating NatPN.
    """

    def __init__(
        self,
        model: PRESCRIBE,
        learning_rate: float = 1e-3,
        learning_rate_decay: bool = False,
        lam1: float = 1e-7,
        data_name: str = "norman",
        transformer: Any = None,
        scheduler: str = "plateau",
        interval: str = "epoch",
        change_step: int = 10,
        reduce_rate: float = 0.25,
        patience: int = 10,
        warmup_steps: int = 512,
        warmup_max_steps: int = 8000,
        lam3: float = 0.01,
        lam2: float = 0.01,
        save_value_only: bool = True,
        adata: sc.AnnData = None,
        control_gene: str = None,
    ):
        """
        Args:
            model: The model to train or evaluate. If training, this *must* be a
                :class:`PRESCRIBE`.
            learning_rate: The learning rate to use for the Adam optimizer.
            learning_rate_decay: Whether to use learning rate decay. If set to ``True``, the
                learning rate schedule is implemented using
                :class:`~torch.optim.lr_scheduler.ReduceLROnPlateau`.
            lam1: The weight of the entropy regularizer in the Bayesian loss.
        """
        super(NaturalPosteriorNetworkLightningModule, self).__init__()
        self.save_hyperparameters()
        self.model = model
        self.learning_rate = learning_rate
        self.learning_rate_decay = learning_rate_decay
        self.loss = BayesianLoss(lam1)
        self.lam2 = lam2
        self.lam3 = lam3

        # We have continuous output
        self.output = "continuous"

        self.transformer = transformer

        self.scheduler = scheduler
        self.interval = interval
        self.change_step = change_step
        self.reduce_rate = reduce_rate

        self.patience = patience

        self.warmup_steps = warmup_steps
        self.warmup_max_steps = warmup_max_steps

        self.control_gene = control_gene
        
        data = sc.read_h5ad(f"/mnt/sdb/BEI_DATA/{data_name}/perturb_processed.h5ad")
        self.components_ = torch.from_numpy(data.uns["pca_components"])
        self.mean_ = torch.from_numpy(data.uns["pca_mean"])
        self.reconstruct_data = lambda x: x @ self.components_.to(x.device) + self.mean_.to(x.device)

        self.rank_loss = ListMLELoss()
        self.adata = adata

        # self.automatic_optimization = False

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = optim.Adam(
            self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5
        )

        if self.scheduler == "plateau":
            name = "reduce_lr_on_plateau"
            schedule_dict = {
                "factor": self.reduce_rate,
                "patience": self.change_step,
                "threshold": 1e-4,
                "min_lr": 1e-6,
            }
        elif self.scheduler == "cosine":
            name = "cosine_with_min_lr"
            schedule_dict = {"min_lr": 1e-6}
        else:
            name = "linear"
            schedule_dict = {}
        scheduler = get_scheduler(
            name=name,
            optimizer=optimizer,
            scheduler_specific_kwargs=schedule_dict,
        )

        optimizers = {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "train/nll" if self.interval == "step" else "val/nll",
                "interval": self.interval,
                "frequency": 1,
            },
        }

        return optimizers

    def configure_callbacks(self) -> List[pl.Callback]:
        return [
            EarlyStopping(
                "val/loss",
                min_delta=1e-3,
                patience=self.patience,
                verbose=True,
                mode="min",
            )
        ]

    def training_step(self, batch: Batch, _batch_idx: int) -> torch.Tensor:

        # Compute the loss
        y_pred, log_prob = self.model(batch)

        ctrl_mask = [p != [-1] for p in batch.pert_idx]
        if self.control_gene is not None:
            ctrl_mask2 = [p != self.control_gene for p in batch.pert]
            ctrl_mask = [a and b for a, b in zip(ctrl_mask, ctrl_mask2)]
        mae_weight = torch.norm(y_pred.maximum_a_posteriori().loc - batch.y_pca, dim=-1)
        # mae_weight = None
        loss, nll, entropy = self.loss.forward(
            y_pred, batch.y_pca, train_mask=ctrl_mask, mae_weight=mae_weight
        )

        # Reconstruction loss ##############################################
        # Small self-distance acceleration entropy reduction
        pesudo_e_distance = 2 * y_pred.nu - y_pred.maximum_a_posteriori().entropy()
        loss3 = self.rank_loss(
            scores=pesudo_e_distance[ctrl_mask], relevance=batch.y_n[ctrl_mask]
        )
        # Large pairwise distance acceleration evidence increase
        loss4 = (
            (
                mae_weight
                * (
                    torch.log(y_pred.nu - 10 + 1e-10)
                    - torch.log(20 - y_pred.nu + 1e-10)
                )
            )
            if mae_weight is not None
            else (torch.log(y_pred.nu - 10 + 1e-10) - torch.log(20 - y_pred.nu + 1e-10))
        )
        loss4 = torch.mean(loss4[ctrl_mask])
        ####################################################################

        # Document the loss and log probability
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/log_prob", log_prob.mean(), prog_bar=True)
        self.log("train/nll", nll, prog_bar=True)
        self.log("train/entropy", entropy, prog_bar=True)
        self.log("train/lr", self.optimizers().param_groups[0]["lr"], prog_bar=True)
        self.log("train/loss3", loss3, prog_bar=True)
        self.log(
            "train/ale",
            y_pred.maximum_a_posteriori().entropy()[ctrl_mask].mean(),
            prog_bar=True,
        )
        self.log("train/nu", y_pred.nu[ctrl_mask].mean(), prog_bar=True)
        self.log("train/pesudo_e_distance", pesudo_e_distance.mean(), prog_bar=True)

        return (
            loss + self.lam2 * loss3 - self.lam3 * loss4
        )

    def validation_step(self, batch: Batch, _batch_idx: int) -> None:

        # Compute the loss
        y_pred, log_prob = self.model(batch)

        ctrl_mask = [p != [-1] for p in batch.pert_idx]
        loss, nll, entropy = self.loss.forward(
            y_pred, batch.y_pca, train_mask=ctrl_mask
        )

        # Document the loss and log probability
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/log_prob", log_prob.mean(), prog_bar=True)
        self.log("val/nll", nll, prog_bar=True)
        self.log("val/entropy", entropy, prog_bar=True)
        self.log("val/nu", y_pred.nu.mean(), prog_bar=True)
        self.log(
            "val/ale", y_pred.maximum_a_posteriori().entropy().mean(), prog_bar=True
        )

    def test_step(self, batch: Batch, _batch_idx: int, dataloader_idx: int = 0) -> None:

        # Compute the loss
        y_pred, log_prob = self.model(batch)

        ctrl_mask = [p != [-1] for p in batch.pert_idx]
        loss, nll, entropy = self.loss.forward(
            y_pred, batch.y_pca, train_mask=ctrl_mask
        )

        y_recon = self.reconstruct_data(y_pred.maximum_a_posteriori().loc)
        y_true = self.reconstruct_data(batch.y_pca)

        # Document the loss and log probability
        self.log("test/loss", loss, prog_bar=True)
        self.log("test/log_prob", log_prob.mean(), prog_bar=True)
        self.log("test/nll", nll, prog_bar=True)
        self.log("test/entropy", entropy, prog_bar=True)

        ctrl_mask = [p != [-1] for p in batch.pert_idx]
        # Filter ctrl
        y_recon = y_recon[ctrl_mask]
        y_true = y_true[ctrl_mask]
        pert_idx_list = [p for p in batch.pert_idx if p != [-1]]
        # Filter no numpy.array
        de_idx = [item for item in batch.de_idx if isinstance(item, np.ndarray)]
        y_recon_de, y_true_de = self._get_de(de_idx, pert_idx_list, y_recon, y_true)

        return (
            self._calculate_unc(y_pred, log_prob=log_prob),
            batch.pert,
            # unpack self._get_de output
            (y_recon, y_true, y_recon_de, y_true_de, y_pred.maximum_a_posteriori().loc),
        )

    def _get_de(self, de_idx, pert_idx_list, y_pred, y_true) -> torch.Tensor:
        de_shape = [de_idx[i].shape[0] for i in range(len(de_idx))]
        de_idx_num = list(set(de_shape))
        if len(de_idx_num) > 1:
            for num in de_idx_num:
                pert_idx_list_temp = []
                predicted_original_temp = []
                original_y_temp = []

                for i in range(len(de_idx)):
                    if de_idx[i].shape[0] == num:
                        pert_idx_list_temp.append(pert_idx_list[i])
                        predicted_original_temp.append(y_pred[i][de_idx[i]])
                        original_y_temp.append(y_true[i][de_idx[i]])

                predicted_original_temp = torch.stack(predicted_original_temp)
                original_y_temp = torch.stack(original_y_temp)
        else:
            de_idx = torch.from_numpy(np.array(de_idx)).to(
                y_true.device
            )  # (batch_size, gene_num)
            row_idx = torch.arange(de_idx.shape[0]).view(-1, 1).to(y_true.device)
            predicted_original_temp = y_pred[row_idx, de_idx]
            original_y_temp = y_true[row_idx, de_idx]
        return predicted_original_temp, original_y_temp

    def _calculate_unc(
        self, y_pred: D.Posterior, log_prob: torch.Tensor, pert_type: int = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Epistemic confidence
        epistemic_conf = log_prob
        log_evidence = self.model.scaler.forward(log_prob)
        evidence = log_evidence.exp()  # (0, +inf)  # 1
        prior_evidence = 1
        prior_proportion = prior_evidence / (prior_evidence + evidence)
        evidence_proportion = 1 - prior_proportion
        epistemic_conf = 10 * evidence_proportion + 10  # (N, 2N)

        # Aleatoric confidence (from negative uncertainty)
        aleatoric_conf = -y_pred.maximum_a_posteriori().entropy()

        return epistemic_conf, aleatoric_conf
