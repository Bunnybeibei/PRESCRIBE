import argparse
from src.model import (
    NaturalPosteriorNetworkLightningModule,
    EvidenceCallback,
)
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger
from src.data.pertdata import *
from src.data.dataloader import PertDataModule
from src.nn import PRESCRIBE
from src.nn.encoder import Encoder
from src.nn.flow import MixFlow
from src.nn.output import MultiNormalOutput
from pathlib import Path
from utils import str2bool, create_logger
import wandb
import scipy.stats as stats
from utils import cacluate_confusion_matrix
from gears.inference import compute_metrics, deeper_analysis
import os
import time

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
# Set wandb offline
os.environ["WANDB_MODE"] = "offline"
import setproctitle

setproctitle.setproctitle(f"test.py")

def train_model():

    # wandb add args
    # Change args to dict
    wandb.init(config=vars(args), project="PRESCRIBE")

    # Seed
    seed_everything(seed=args.seed, workers=True)

    if args.output_dim > args.latent_dim:
        print(f"latent_dim must be less than or equal to output_dim")
        raise ValueError("latent_dim must be less than or equal to output_dim")

    # Logger
    if args.log_to == "wandb":
        logger = WandbLogger(
            name=f"model_seed_{args.seed}_{args.data_name}",
            project="uncertainty",
            dir="wandb_file",
            config={
                "seed": args.seed,
                "data_name": args.data_name,
                "backbone": args.backbone,
            },
            log_model=False,
        )
    else:
        logger = TensorBoardLogger(
            info_path, name=f"model_seed_{args.seed}_{args.data_name}"
        )

    # Load the data
    pert_data = LoadData(
        data_name=args.data_name,
        seed=args.seed,
        backbone=args.backbone,
    )

    edge_index, edge_weight, pert_reindex = Get_Graph(
        pert_data, args.seed, overlap=True
    )

    data = PertDataModule(
        pert_data=pert_data,
        edge_index=edge_index,
        edge_weight=edge_weight,
        batch_size=args.batch_size,
        pert_reindex=pert_reindex,
        backbone=args.backbone,
        save_path="scLLM_weights/{}/pca/{}/processed".format(
            args.backbone, args.data_name
        ),
        is_stratified=False,
        use_prior=False,
        # resplit=True,
        # split_seed=args.split_seed,
        seed=args.seed,
    )

    # Model
    encoder = Encoder(
        latent_dim=args.latent_dim,
        backbone="scGPT",
        pert_num=pert_data.nodes_num,
    )

    flow = MixFlow(
        dim=args.latent_dim,
        num_layers=args.flow_layers,
        flow_size=args.flow_size,
        n_hidden=args.flow_n_hidden,
        maf_layers=args.maf_layers,
    )

    output = MultiNormalOutput(
        latent_dim=args.latent_dim,
        output_dim=args.output_dim,
        use_prior=True,
        data_name=args.data_name,
    )

    model = PRESCRIBE(
        latent_dim=args.latent_dim,
        num_perts=pert_data.num_pert,
        encoder=encoder,
        flow=flow,
        output=output,
        certainty_budget=args.budget,
        bound=args.bound,
        output_dim=args.output_dim,
    )

    # Trainer
    trainer_checkpoint = ModelCheckpoint(
        tmp_dir / "training",
        monitor="val/loss",
        mode="min",
        save_top_k=0,
    )
    test_callback = EvidenceCallback(
        metrics_names=["pred", "truth", "pred_de", "truth_de"]
    )

    wandb.require(experiment="service")

    if args.load_from:
        print(f"Load from {args.load_from}")
        best_module = NaturalPosteriorNetworkLightningModule.load_from_checkpoint(
            args.load_from, map_location="cpu"
        )
    else:
        best_module = NaturalPosteriorNetworkLightningModule(
            model=model,
            learning_rate_decay=True,
            learning_rate=args.lr,
            lam1=args.lam1,
            scheduler=args.scheduler,
            interval=args.interval,
            change_step=args.change_step,
            reduce_rate=args.reduce_rate,
            patience=3 if args.debug else 3,
            warmup_steps=args.warmup_steps,
            warmup_max_steps=args.warmup_max_steps,
            lam3=args.lam3,
            lam2=args.lam2,
            save_value_only=False,
            data_name=args.data_name,
            adata=pert_data.adata,
            # control_gene="CEBPA+ctrl",
        )
        print(args.scheduler, args.interval, args.change_step, args.reduce_rate)
    trainer = Trainer(
        deterministic=True,
        callbacks=[trainer_checkpoint, test_callback],
        max_epochs=50,
        devices=1,
        logger=logger,
        log_every_n_steps=5,  # 10 if args.debug else
        accelerator="gpu",
        check_val_every_n_epoch=1,
        # val_check_interval=0.01,
        accumulate_grad_batches=args.accumulate_grad_batches,
        # num_sanity_val_steps=0,
        # limit_train_batches=None if (args.debug) | (not args.coarse) else 0.1,
        # limit_val_batches=None if (args.debug) | (not args.coarse) else 0.1,
        # limit_train_batches=0.1,
        # limit_test_batches=0.01,
    )
    # Test
    trainer.test(model=best_module, datamodule=data)
    # Result save
    test_res = test_callback.result
    test_metrics, test_pert_res = compute_metrics(test_res)
    print(test_metrics)

    deeper_res = deeper_analysis(pert_data.adata, test_res)
    deeper_res = pd.DataFrame(deeper_res).T

    print(deeper_res["pearson_delta"].mean())
    print(deeper_res["pearson_delta_top20_de"].mean())
    print(deeper_res["frac_correct_direction_all"].mean())
    print(deeper_res["frac_correct_direction_20"].mean())
    print(deeper_res.describe())

    # deeper_res['epi'] is the average of epistemic_conf in the test_res group by different pert_cat
    for pert in set(list(test_res["pert_cat"])):
        mask = test_res["pert_cat"] == pert
        deeper_res.loc[pert, "epi"] = test_res["epistemic_conf"][mask].mean()
        deeper_res.loc[pert, "ale"] = test_res["aleatoric_conf"][mask].mean()

    deeper_res["n"] = 2 * deeper_res["epi"] + deeper_res["ale"]

    deeper_res["n_rank"] = deeper_res["n"].rank()
    # inverse pearson_delta
    deeper_res["pearson_delta_rank"] = deeper_res["pearson_delta"].rank()
    spcc = stats.spearmanr(deeper_res["n_rank"], deeper_res["pearson_delta"])
    
    print(
        "SPCC between var and pearson_delta is: ",
        stats.spearmanr(deeper_res["n_rank"], deeper_res["pearson_delta"]),
    )
    accuracy, conf_matrix = cacluate_confusion_matrix(
        data=deeper_res, y_metric="n", x_metric="pearson_delta", need_log=True
    )

    # Log wandb sweep hyperparameters and
    # Sweep info
    # lam2, lam3, lam1, latent_dim, budget
    # Test info
    # Pearson_delta, pearson_delta_top20_de, frac_correct_direction_all, frac_correct_direction_20
    # SPCC, accuracy, confusion_matrix
    # log_dict = {xxx: xxx}
    with open(f"Sweep.txt", "a") as f:
        f.write(
            f"lam2: {args.lam2}, lam3: {args.lam3}, lam1: {args.lam1}, budget: {args.budget}\n"
        )
        f.write(
            f"Pearson_delta: {deeper_res['pearson_delta'].mean()}, pearson_delta_top20_de: {deeper_res['pearson_delta_top20_de'].mean()}, frac_correct_direction_all: {deeper_res['frac_correct_direction_all'].mean()}, frac_correct_direction_20: {deeper_res['frac_correct_direction_20'].mean()}\n"
        )
        f.write(
            f"SPCC: {spcc}, accuracy: {accuracy}, confusion_matrix: {conf_matrix}\n"
        )
        # f.write(f"use_prior: {args.use_prior}\n")
        f.write("\n")

    # Filter 5% of low n
    deeper_res1 = deeper_res.sort_values(by='n', ascending=False)
    deeper_res1 = deeper_res1.iloc[:int(len(deeper_res1) * 0.95)]
    print(deeper_res1["pearson_delta"].mean())
    print(deeper_res1["pearson_delta_top20_de"].mean())
    print(deeper_res1["frac_correct_direction_all"].mean())
    print(deeper_res1["frac_correct_direction_20"].mean())
    print('\n')

    # Filter 10% of low n
    deeper_res2 = deeper_res.sort_values(by='n', ascending=False)
    deeper_res2 = deeper_res2.iloc[:int(len(deeper_res2) * 0.9)]
    print(deeper_res2["pearson_delta"].mean())
    print(deeper_res2["pearson_delta_top20_de"].mean())
    print(deeper_res2["frac_correct_direction_all"].mean())
    print(deeper_res2["frac_correct_direction_20"].mean())
    print('\n')


if __name__ == "__main__":
    # Settings
    parser = argparse.ArgumentParser(description="Process some integers.")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--load_from", type=str, default="")
    parser.add_argument("--data_name", type=str, default="norman")
    parser.add_argument("--log_to", type=str, default="wandb")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=0)

    # Parameters
    parser.add_argument("--debug", type=str2bool, default=True)
    parser.add_argument("--flow_layers", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--flow_size", type=float, default=0.7742313838812596)
    parser.add_argument("--flow_n_hidden", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--maf_layers", type=int, default=10)

    # Sweep parameters
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accumulate_grad_batches", type=int, default=4)
    parser.add_argument("--log_prob_positive", type=str2bool, default=False)
    parser.add_argument("--scheduler", type=str, default="plateau")
    parser.add_argument("--interval", type=str, default="epoch")
    parser.add_argument("--lam1", type=float, default=1e-7)
    parser.add_argument("--change_step", type=int, default=2)
    parser.add_argument("--reduce_rate", type=float, default=0.99)
    parser.add_argument("--budget", type=str, default="exp")
    parser.add_argument("--bound", type=int, default=30)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--output_dim", type=int, default=10)
    parser.add_argument("--lam3", type=float, default=1e-5)
    parser.add_argument("--lam2", type=float, default=0.1)
    # warmup
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--warmup_max_steps", type=int, default=int(875 * 1.25))
    parser.add_argument("--warmup_lr", type=float, default=1e-3)

    args = parser.parse_args()

    # Loggers
    info_path = f"Sweep"

    print_logger = create_logger(info_path, name=f"Sweep")

    info_path = Path(info_path)

    # Checkpoints
    tmp_dir = Path(f"Sweep")

    train_model()