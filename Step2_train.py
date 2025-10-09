import argparse
import os
import time
from pathlib import Path

import pandas as pd
import scipy.stats as stats
import setproctitle
import torch
import wandb
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger

from src.data.dataloader import PertDataModule
from src.data.pertdata import Get_Graph, LoadData
from src.model import (
    EvidenceCallback,
    NaturalPosteriorNetworkFlowLightningModule,
    NaturalPosteriorNetworkLightningModule,
)
from src.nn import PRESCRIBE
from src.nn.encoder import Encoder
from src.nn.flow import MixFlow
from src.nn.output import MultiNormalOutput
from utils import (
    cacluate_confusion_matrix,
    calculate_ece,
    str2bool,
)
from gears.inference import compute_metrics, deeper_analysis

# --- Environment Setup ---

def setup_environment():
    """Configures CUDA and process title for the script."""
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["WANDB_MODE"] = "offline"  # Set wandb to offline mode
    setproctitle.setproctitle("main.py")

# --- Helper Functions for train_model ---

def setup_logging_and_paths(args):
    """Initializes loggers and creates necessary directories."""
    info_path = Path("Sweep")
    info_path.mkdir(exist_ok=True)
    
    if args.log_to == "wandb":
        wandb.init(config=vars(args), project="PRESCRIBE")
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
        
    return logger, info_path


def load_and_preprocess_data(args):
    """Loads and preprocesses the dataset, returning the data module."""
    pert_data = LoadData(
        data_name=args.data_name, seed=args.seed, backbone=args.backbone
    )
    edge_index, edge_weight, pert_reindex = Get_Graph(pert_data, args.seed, overlap=True)
    
    data_module = PertDataModule(
        pert_data=pert_data,
        edge_index=edge_index,
        edge_weight=edge_weight,
        batch_size=args.batch_size,
        pert_reindex=pert_reindex,
        backbone=args.backbone,
        save_path=f"scLLM_weights/{args.backbone}/{args.data_name}/pca/processed",
        is_stratified=False,
        use_prior=False,
        seed=args.seed,
    )
    return data_module, pert_data


def build_model(args, pert_data):
    """Builds and returns the PRESCRIBE model components."""
    encoder = Encoder(
        latent_dim=args.latent_dim, backbone="scGPT", pert_num=pert_data.nodes_num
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
    return model


def run_warmup(args, model, data_module, logger):
    """Performs the warmup training phase if specified."""
    if args.warmup_epochs <= 0:
        return
        
    print("Starting warmup phase...")
    warmup_module = NaturalPosteriorNetworkFlowLightningModule(
        model,
        learning_rate=args.warmup_lr,
        early_stopping=False,
        stage="warmup",
        log_prob_positive=args.log_prob_positive,
    )
    
    trainer = Trainer(
        max_epochs=args.warmup_epochs,
        accumulate_grad_batches=args.accumulate_grad_batches,
        logger=logger,
        log_every_n_steps=1,
        # limit_train_batches=0.1,  # For faster debugging/iterations
        check_val_every_n_epoch=1,
    )
    trainer.fit(warmup_module, data_module)
    torch.cuda.empty_cache()
    print("Warmup phase finished.")


def create_main_trainer_module(args, model, pert_data):
    """Creates the main training module, loading from checkpoint if specified."""
    if args.load_from:
        print(f"Loading model from checkpoint: {args.load_from}")
        return NaturalPosteriorNetworkLightningModule.load_from_checkpoint(
            args.load_from, map_location="cpu"
        )
    else:
        return NaturalPosteriorNetworkLightningModule(
            model=model,
            learning_rate_decay=True,
            learning_rate=args.lr,
            entropy_weight=args.entropy_weight,
            scheduler=args.scheduler,
            interval=args.interval,
            change_step=args.change_step,
            reduce_rate=args.reduce_rate,
            patience=3,
            warmup_steps=args.warmup_steps,
            warmup_max_steps=args.warmup_max_steps,
            lambda2=args.lambda2,
            lambda1=args.lambda1,
            save_value_only=False,
            data_name=args.data_name,
            adata=pert_data.adata,
        )

def analyze_and_log_results(args, test_res, pert_data, time_per_epoch):
    """Computes final metrics, performs deeper analysis, and logs all results."""
    test_metrics, _ = compute_metrics(test_res)
    print("Test Metrics:\n", test_metrics)

    deeper_res = pd.DataFrame(deeper_analysis(pert_data.adata, test_res)).T

    # Calculate uncertainty and ECE
    for pert in set(list(test_res["pert_cat"])):
        mask = test_res["pert_cat"] == pert
        deeper_res.loc[pert, "epi"] = test_res["epistemic_conf"][mask].mean()
        deeper_res.loc[pert, "ale"] = test_res["aleatoric_conf"][mask].mean()

    deeper_res["n"] = 2 * deeper_res["epi"] + deeper_res["ale"]
    ece = calculate_ece(deeper_res['pearson_delta'], deeper_res['n'])
    
    # Calculate correlations and confusion matrix
    deeper_res["n_rank"] = deeper_res["n"].rank()
    deeper_res["pearson_delta_rank"] = deeper_res["pearson_delta"].rank()
    spcc = stats.spearmanr(deeper_res["n_rank"], deeper_res["pearson_delta"])
    accuracy, conf_matrix = cacluate_confusion_matrix(
        data=deeper_res, y_metric="n", x_metric="pearson_delta", need_log=True
    )

    print(f"SPCC between uncertainty and pearson_delta: {spcc.correlation:.4f}")

    # Log results to a file
    log_content = (
        f"lambda1: {args.lambda1}, lambda2: {args.lambda2}, "
        f"entropy_weight: {args.entropy_weight}, budget: {args.budget}\n"
        f"Pearson_delta: {deeper_res['pearson_delta'].mean():.4f}, "
        f"pearson_delta_top20_de: {deeper_res['pearson_delta_top20_de'].mean():.4f}, "
        f"frac_correct_direction_all: {deeper_res['frac_correct_direction_all'].mean():.4f}, "
        f"frac_correct_direction_20: {deeper_res['frac_correct_direction_20'].mean():.4f}\n"
        f"SPCC: {spcc.correlation:.4f}, p-value: {spcc.pvalue:.4f}, accuracy: {accuracy:.4f}, "
        f"confusion_matrix: {conf_matrix}\n"
        f"ECE: {ece:.4f}\n"
        f"Training time per epoch: {time_per_epoch:.2f} seconds\n\n"
    )

    with open("Sweep.txt", "a") as f:
        f.write(log_content)

    # Performance after filtering low-confidence predictions
    for percentile in [0.95, 0.90]:
        print(f"\n--- Metrics After Filtering Bottom {(1-percentile)*100:.0f}% ---")
        filtered_res = deeper_res.sort_values(by='n', ascending=False).iloc[:int(len(deeper_res) * percentile)]
        print(f"Mean Pearson Delta: {filtered_res['pearson_delta'].mean():.4f}")
        print(f"Mean Pearson Delta (Top 20 DE): {filtered_res['pearson_delta_top20_de'].mean():.4f}")
        print(f"Mean Frac Correct Direction: {filtered_res['frac_correct_direction_all'].mean():.4f}")
        print(f"Mean Frac Correct Direction (Top 20 DE): {filtered_res['frac_correct_direction_20'].mean():.4f}")


# --- Main Training Function ---

def train_model():
    """
    Main function to orchestrate the model training, validation, and testing pipeline.
    """
    # Seeding and validation
    seed_everything(seed=args.seed, workers=True)
    if args.output_dim > args.latent_dim:
        raise ValueError("latent_dim must be less than or equal to output_dim")

    # Setup
    logger, checkpoint_dir = setup_logging_and_paths(args)
    data_module, pert_data = load_and_preprocess_data(args)
    model = build_model(args, pert_data)

    # Optional warmup phase
    run_warmup(args, model, data_module, logger)

    # Main training phase
    train_module = create_main_trainer_module(args, model, pert_data)

    checkpoint_callback = ModelCheckpoint(
        checkpoint_dir / "training", monitor="val/loss", mode="min", save_top_k=1
    )
    test_callback = EvidenceCallback(metrics_names=["pred", "truth", "pred_de", "truth_de"])

    trainer = Trainer(
        deterministic=True,
        callbacks=[checkpoint_callback, test_callback],
        max_epochs=50,  # Set desired number of epochs
        devices=1,
        accelerator="gpu",
        logger=logger,
        log_every_n_steps=5,
        check_val_every_n_epoch=1,
        accumulate_grad_batches=args.accumulate_grad_batches,
        # limit_train_batches=0.1,  # For faster debugging/iterations
    )

    start_time = time.time()
    trainer.fit(model=train_module, datamodule=data_module)
    end_time = time.time()
    
    epochs_trained = trainer.current_epoch if trainer.current_epoch > 0 else 1
    time_per_epoch = (end_time - start_time) / epochs_trained
    print(f"Training time per epoch: {time_per_epoch:.2f} seconds")

    # Testing phase
    try:
        print(f"Loading best model from checkpoint: {checkpoint_callback.best_model_path}")
        best_module = NaturalPosteriorNetworkLightningModule.load_from_checkpoint(
            checkpoint_callback.best_model_path
        )
    except Exception as e:
        print(f"Could not load best model checkpoint, using last model state. Error: {e}")
        best_module = train_module

    trainer.test(model=best_module, datamodule=data_module)

    # Analysis and logging
    test_res = test_callback.result
    analyze_and_log_results(args, test_res, pert_data, time_per_epoch)


# --- Argument Parsing and Script Execution ---

def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Train the PRESCRIBE model.")

    # General Settings
    parser.add_argument("--seed", type=int, default=3407, help="Random seed for reproducibility.")
    parser.add_argument("--load_from", type=str, default="", help="Path to a model checkpoint to load from.")
    parser.add_argument("--data_name", type=str, default="norman", help="Name of the dataset to use.")
    parser.add_argument("--log_to", type=str, default="wandb", choices=["wandb", "tensorboard"], help="Logging destination.")
    parser.add_argument("--backbone", type=str, default=None, help="Backbone model name.")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Number of warmup epochs.")
    parser.add_argument("--split_seed", type=int, default=0, help="Seed for data splitting.")
    parser.add_argument("--debug", type=str2bool, default=True, help="Enable debug mode.")

    # Model and Flow Parameters
    parser.add_argument("--latent_dim", type=int, default=64, help="Dimension of the latent space.")
    parser.add_argument("--output_dim", type=int, default=10, help="Dimension of the model output.")
    parser.add_argument("--flow_layers", type=int, default=10, help="Number of layers in the flow model.")
    parser.add_argument("--flow_size", type=float, default=0.774, help="Size parameter for the flow model.")
    parser.add_argument("--flow_n_hidden", type=int, default=2, help="Number of hidden layers in the flow's MLP.")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate.")
    parser.add_argument("--maf_layers", type=int, default=10, help="Number of layers for MAF.")

    # Training Hyperparameters
    parser.add_argument("--batch_size", type=int, default=4096, help="Batch size for training.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the main training phase.")
    parser.add_argument("--accumulate_grad_batches", type=int, default=4, help="Accumulate gradients over N batches.")
    parser.add_argument("--log_prob_positive", type=str2bool, default=False, help="Use positive log probability.")
    parser.add_argument("--scheduler", type=str, default="plateau", help="Learning rate scheduler type.")
    parser.add_argument("--interval", type=str, default="epoch", help="LR scheduler interval (epoch or step).")
    parser.add_argument("--change_step", type=int, default=2, help="Step size for certain schedulers.")
    parser.add_argument("--reduce_rate", type=float, default=0.99, help="Reduction rate for certain schedulers.")
    
    # Loss and Regularization
    parser.add_argument("--entropy_weight", type=float, default=1e-5, help="Weight for the entropy term in the loss.")
    parser.add_argument("--budget", type=str, default="exp", help="Certainty budget function.")
    parser.add_argument("--bound", type=int, default=30, help="Bound for the budget function.")
    parser.add_argument("--lambda1", type=float, default=0.1, help="Lambda1 regularization weight.")
    parser.add_argument("--lambda2", type=float, default=1e-5, help="Lambda2 regularization weight.")

    # Warmup Hyperparameters
    parser.add_argument("--warmup_lr", type=float, default=1e-3, help="Learning rate for the warmup phase.")
    parser.add_argument("--warmup_steps", type=int, default=0, help="Number of linear warmup steps.")
    parser.add_argument("--warmup_max_steps", type=int, default=int(875 * 1.25), help="Max steps for cosine scheduler warmup.")
    
    return parser.parse_args()


if __name__ == "__main__":
    setup_environment()
    args = parse_arguments()
    train_model()