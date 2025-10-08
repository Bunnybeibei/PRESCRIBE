import argparse
import os
from pathlib import Path

import pandas as pd
import scipy.stats as stats
import setproctitle
import torch
import wandb
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger

from src.data.dataloader import PertDataModule
from src.data.pertdata import Get_Graph, LoadData
from src.model import (
    EvidenceCallback,
    NaturalPosteriorNetworkLightningModule,
)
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
    setproctitle.setproctitle("test.py")

# --- Helper Functions ---

def setup_logging_and_paths(args):
    """Initializes loggers and creates necessary directories."""
    info_path = Path("Sweep_Test")
    info_path.mkdir(exist_ok=True)
    
    if args.log_to == "wandb":
        wandb.init(config=vars(args), project="PRESCRIBE_Test")
        logger = WandbLogger(
            name=f"test_seed_{args.seed}_{args.data_name}",
            project="uncertainty_test",
            dir="wandb_file_test",
            config=vars(args),
            log_model=False,
        )
    else:
        logger = TensorBoardLogger(
            info_path, name=f"test_seed_{args.seed}_{args.data_name}"
        )
    return logger

def load_and_preprocess_data(args):
    """Loads and preprocesses the dataset for testing."""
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
        seed=args.seed,
    )
    return data_module, pert_data

def analyze_and_log_results(args, test_res, pert_data):
    """Computes final metrics, performs deeper analysis, and logs all results."""
    print("--- Starting Post-Test Analysis ---")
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
    
    # Calculate correlations
    deeper_res["n_rank"] = deeper_res["n"].rank()
    spcc = stats.spearmanr(deeper_res["n_rank"], deeper_res["pearson_delta"])
    print(f"SPCC between uncertainty and pearson_delta: {spcc.correlation:.4f}")

    # Log key results to a file
    log_content = (
        f"--- Test Results for Checkpoint: {args.load_from} ---\n"
        f"Data: {args.data_name}, Seed: {args.seed}\n"
        f"Mean Pearson Delta: {deeper_res['pearson_delta'].mean():.4f}\n"
        f"Mean Pearson Delta (Top 20 DE): {deeper_res['pearson_delta_top20_de'].mean():.4f}\n"
        f"SPCC: {spcc.correlation:.4f}\n"
        f"ECE: {ece:.4f}\n\n"
    )

    with open("Test_Results.txt", "a") as f:
        f.write(log_content)
    print(log_content)
    
    # Performance after filtering low-confidence predictions
    for percentile in [0.95, 0.90]:
        print(f"\n--- Metrics After Filtering Bottom {(1-percentile)*100:.0f}% ---")
        filtered_res = deeper_res.sort_values(by='n', ascending=False).iloc[:int(len(deeper_res) * percentile)]
        print(f"Mean Pearson Delta: {filtered_res['pearson_delta'].mean():.4f}")
        print(f"Mean Pearson Delta (Top 20 DE): {filtered_res['pearson_delta_top20_de'].mean():.4f}")

# --- Main Testing Function ---

def test_model():
    """
    Main function to orchestrate the model testing pipeline.
    """
    # Seeding
    seed_everything(seed=args.seed, workers=True)

    # Setup logging and data
    logger = setup_logging_and_paths(args)
    data_module, pert_data = load_and_preprocess_data(args)
    
    # Load the LightningModule from the specified checkpoint
    print(f"Loading model from checkpoint: {args.load_from}")
    if not os.path.exists(args.load_from):
        raise FileNotFoundError(f"Checkpoint file not found: {args.load_from}")
        
    test_module = NaturalPosteriorNetworkLightningModule.load_from_checkpoint(
        args.load_from,
        map_location="cpu" # Load to CPU first, Trainer will move it to GPU
    )

    # Setup the callback to collect test results
    test_callback = EvidenceCallback(metrics_names=["pred", "truth", "pred_de", "truth_de"])

    # Configure the Trainer for testing
    trainer = Trainer(
        deterministic=True,
        callbacks=[test_callback],
        devices=1,
        accelerator="gpu",
        logger=logger,
    )

    # Run the test
    print("--- Starting Testing ---")
    trainer.test(model=test_module, datamodule=data_module)
    print("--- Testing Finished ---")

    # Analyze and log the results
    test_res = test_callback.result
    analyze_and_log_results(args, test_res, pert_data)


# --- Argument Parsing and Script Execution ---

def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Test a pre-trained PRESCRIBE model.")

    # --- Required Arguments ---
    parser.add_argument(
        "--load_from", 
        type=str, 
        required=True, 
        help="Path to the model checkpoint (.ckpt) file to load for testing."
    )

    # --- General Settings ---
    parser.add_argument("--seed", type=int, default=3407, help="Random seed for reproducibility.")
    parser.add_argument("--data_name", type=str, default="norman", help="Name of the dataset to use.")
    parser.add_argument("--log_to", type=str, default="wandb", choices=["wandb", "tensorboard"], help="Logging destination.")
    parser.add_argument("--backbone", type=str, default=None, help="Backbone model name used during training.")
    
    # --- Data and Model Parameters (should match the loaded model) ---
    parser.add_argument("--batch_size", type=int, default=4096, help="Batch size for testing.")
    
    # Add other arguments from the original script that might be needed for logging or data setup
    # These are often not used directly but are good to have for consistency.
    parser.add_argument("--latent_dim", type=int, default=64, help="Dimension of the latent space.")
    parser.add_argument("--output_dim", type=int, default=10, help="Dimension of the model output.")
    parser.add_argument("--budget", type=str, default="exp", help="Certainty budget function.")
    parser.add_argument("--lambda1", type=float, default=0.1, help="Lambda1 regularization weight (for logging).")
    parser.add_argument("--lambda2", type=float, default=1e-5, help="Lambda2 regularization weight (for logging).")
    parser.add_argument("--entropy_weight", type=float, default=1e-7, help="Entropy weight (for logging).")

    return parser.parse_args()


if __name__ == "__main__":
    setup_environment()
    args = parse_arguments()
    test_model()