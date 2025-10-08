# -*- coding: utf-8 -*-
"""
A collection of utility functions for data processing, model evaluation, and general tasks
in a single-cell perturbation analysis workflow.
"""

# =============================================================================
# 1. Imports
# =============================================================================
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import scipy
from scipy import stats
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data, DataLoader
from torch_geometric.utils import k_hop_subgraph

# Assuming 'scperturb' is a custom library available in the environment
# from scperturb import *


# =============================================================================
# 2. Functions
# =============================================================================

def calculate_ece(
    accuracy: np.ndarray, confidence: np.ndarray, num_bins: int = 5
) -> float:
    """
    Calculates a variant of the Expected Calibration Error (ECE) based on percentiles.

    This function bins samples by confidence to ensure each bin has a roughly equal
    number of samples, then compares the empirical cumulative distribution of accuracy
    to a theoretical uniform distribution.

    Args:
        accuracy: A boolean or 0/1 array indicating if each prediction was accurate.
        confidence: An array of prediction confidence scores, used for binning.
        num_bins: The number of bins to use.

    Returns:
        The square root of the calibration error (analogous to an RMSE).
    """
    if len(accuracy) != len(confidence):
        raise ValueError("Length of accuracy and confidence arrays must be the same.")
    if len(accuracy) == 0:
        return 0.0

    # Sort by confidence
    sorted_indices = np.argsort(confidence)
    accuracy_sorted = accuracy[sorted_indices]
    confidence_sorted = confidence[sorted_indices]

    # Define bin edges using percentiles for equal-sized bins
    bin_edges = np.percentile(confidence_sorted, np.linspace(0, 100, num_bins + 1))
    
    # Use np.digitize for robust and efficient bin assignment
    bin_indices = np.digitize(confidence_sorted, bin_edges, right=False)
    bin_indices[bin_indices > num_bins] = num_bins
    bin_indices[bin_indices == 0] = 1

    ece_sq_sum = 0.0
    for i in range(1, num_bins + 1):
        in_bin_mask = (bin_indices == i)
        if not np.any(in_bin_mask):
            continue

        bin_accuracy = np.mean(accuracy_sorted[in_bin_mask])
        estimated_percentile = np.mean(accuracy_sorted < bin_accuracy)
        expected_percentile = i / num_bins
        
        ece_sq_sum += (estimated_percentile - expected_percentile) ** 2
        
    return np.sqrt(ece_sq_sum)


def cacluate_confusion_matrix(
    data: pd.DataFrame,
    save_dir: str = "confusion_matrix.png",
    n_bins: int = 5,
    y_metric: str = "epistemic_conf",
    x_metric: str = "rmse_original",
    title: str = "Confusion Matrix (Lower Triangle)",
    reverse_y: bool = False,
    need_log: bool = False,
) -> Optional[Tuple[float, np.ndarray]]:
    """
    Bins data based on two metrics, then computes and plots a confusion matrix.

    Args:
        data: DataFrame containing the metric data.
        save_dir: Path to save the output plot.
        n_bins: Number of bins to create.
        y_metric: Column name for the Y-axis metric.
        x_metric: Column name for the X-axis metric.
        title: Title for the plot.
        reverse_y: Whether to reverse the Y-axis bin labels.
        need_log: If True, returns the accuracy and confusion matrix.

    Returns:
        If need_log is True, a tuple containing (accuracy, confusion_matrix).
    """
    assert 100 % n_bins == 0, "n_bins must be a factor of 100"
    
    df = data.copy()
    df.replace([np.inf, -np.inf], [1e9, -1e9], inplace=True)
    df.dropna(subset=[x_metric, y_metric], inplace=True)

    def _create_binned_data(series: pd.Series, is_y_axis: bool) -> pd.Series:
        labels = range(n_bins)
        if reverse_y and is_y_axis:
            labels = labels[::-1]
        
        try:
            # Attempt to bin by quantiles (equal number of samples)
            percentiles = np.linspace(0, 100, n_bins + 1)
            bins = np.percentile(series, percentiles)
            if pd.Series(bins).nunique() < len(bins):
                raise ValueError("Quantiles are not unique.")
            return pd.cut(series, bins=bins, labels=labels, include_lowest=True)
        except ValueError:
            # Fallback: bin by value range (equal width)
            print(f"Warning for '{series.name}': Could not create unique quantile bins. "
                  "Falling back to equal-interval bins.")
            return pd.cut(series, bins=n_bins, labels=labels, include_lowest=True)

    df[f"{y_metric}_class"] = _create_binned_data(df[y_metric], is_y_axis=True)
    df[f"{x_metric}_class"] = _create_binned_data(df[x_metric], is_y_axis=False)
    
    df.dropna(subset=[f"{y_metric}_class", f"{x_metric}_class"], inplace=True)

    conf_matrix = confusion_matrix(
        y_true=df[f"{y_metric}_class"], y_pred=df[f"{x_metric}_class"]
    )
    accuracy = np.trace(conf_matrix) / np.sum(conf_matrix) if np.sum(conf_matrix) > 0 else 0
    
    # Plotting
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        conf_matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=range(n_bins), yticklabels=range(n_bins)
    )
    plt.title(title)
    plt.ylabel(y_metric)
    plt.xlabel(x_metric)
    plt.savefig(save_dir, bbox_inches='tight', dpi=300)
    plt.show()

    if need_log:
        return accuracy, conf_matrix
    return None


def create_logger(logger_file_path: str, name: str) -> logging.Logger:
    """
    Creates a logger instance that outputs to both a file and the console.

    Args:
        logger_file_path: Directory to save the log file.
        name: Name of the logger, also used as the log filename.

    Returns:
        A configured logger instance.
    """
    os.makedirs(logger_file_path, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Prevent adding duplicate handlers if the function is called multiple times
    if logger.hasHandlers():
        logger.handlers.clear()

    # File Handler
    log_path = os.path.join(logger_file_path, f"{name}.log")
    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # Global exception hook to log uncaught exceptions
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    sys.excepthook = handle_exception

    return logger


def str2bool(val: str) -> bool:
    """
    Convert a string representation of truth to True or False.
    
    Args:
        val: The string to convert.
    
    Returns:
        The boolean representation.
    """
    val_lower = val.lower()
    if val_lower in ("yes", "y", "true", "t", "1"):
        return True
    elif val_lower in ("no", "n", "false", "f", "0"):
        return False
    else:
        raise ValueError(f"Invalid truth value: {val}")


def Safe_X(adata: ad.AnnData) -> np.ndarray:
    """
    Safely gets the .X attribute from an AnnData object, converting it to a
    dense numpy array if it is sparse.

    Args:
        adata: An anndata.AnnData object.
    
    Returns:
        A dense numpy array representation of adata.X.
    """
    if scipy.sparse.issparse(adata.X):
        return adata.X.toarray()
    return adata.X


def Process_E_distance(
    file: Union[str, pd.DataFrame],
    min_q: float = 0.005,
    max_q: float = 0.9,
    max_value: int = 60,
    min_value: int = 50,
    benchmark: str = 'control',
    col_to_transform: str = 'edist',
    train_gene: Optional[List[str]] = None,
    **kwargs  # To accept unused 'control' argument from original call
) -> Dict[str, float]:
    """
    Processes, clips, and linearly scales a distance metric from a file or DataFrame.

    Args:
        file: Path to a CSV file or a DataFrame.
        min_q: Source data quantile for the lower bound of the scaling.
        max_q: Source data quantile for the upper bound of the scaling.
        max_value: Target maximum value after transformation.
        min_value: Target minimum value after transformation.
        benchmark: Name of the control/benchmark condition.
        col_to_transform: Name of the column to transform.
        train_gene: If provided, quantiles are calculated using only these genes.

    Returns:
        A dictionary mapping 'condition' to the transformed value.
    """
    df = pd.read_csv(file) if isinstance(file, str) else file.copy()
    if 'n' in df.columns:
        df = df[df['n'] == 1.0].copy()

    df_for_stats = df[df['condition'] != benchmark]
    if train_gene:
        df_for_stats = df_for_stats[df_for_stats['condition'].isin(train_gene)]

    q_low = df_for_stats[col_to_transform].quantile(min_q)
    q_high = df_for_stats[col_to_transform].quantile(max_q)
    mean_val = df_for_stats[col_to_transform].mean()
    
    transform_col = f'{col_to_transform}_transform'
    
    # Use np.interp for efficient linear interpolation and clipping
    df[transform_col] = np.interp(df[col_to_transform], [q_low, q_high], [min_value, max_value])

    # Use .loc for safe assignment to avoid SettingWithCopyWarning
    df.loc[df['condition'] == benchmark, transform_col] = mean_val
    if col_to_transform == 'edist' and 'significant_adj_new' in df.columns:
        df.loc[~df['significant_adj_new'], transform_col] = min_value

    return dict(zip(df['condition'], df[transform_col]))


def Nomalize_Pert(
    pert_original_list, split_old="_", split_new="+", return_pert_type=False):
    # Unifiy perturbation form
    new_p = {}
    pert_gene = []
    for key in pert_original_list:
        p = key.split(split_old)
        pert_gene.extend(p)
        # print(pert_gene)
        if len(p) == 1 and (p[0] == "ctrl" or p[0] == "control"):
            new_p["control"] = "ctrl"
            new_p["ctrl"] = "ctrl"
        elif len(p) < 2:
            p.append("ctrl")
            new_p[key] = split_new.join(sorted(p))
        else:
            new_p[key] = split_new.join(sorted(p))
    if return_pert_type:
        return new_p, list(set(pert_gene))
    return new_p