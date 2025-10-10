import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from gears import PertData


def Gene_filter(gene_set: List[str], backbone: str, data_name: str) -> List[str]:
    """
    Filters a gene set to match a pre-trained backbone's vocabulary.

    This function takes a list of gene names from a dataset, finds the common genes
    present in a pre-trained backbone model, and saves the filtered artifacts
    (ordered embeddings, vocabulary, and an index map) for downstream use.

    ## Args
    **gene_set**: A list of gene names from the dataset.
    **backbone**: The name of the pre-trained backbone model.
    **data_name**: The name of the dataset, used for creating output paths.

    ## Returns
    The filtered and alphabetically sorted list of common gene names.
    """
    # Define the expected path for the backbone's pre-trained gene embeddings.
    embedding_path = Path(f"scLLM_weights/{backbone}/gene_emb.pkl")

    # 1. Load the pre-trained gene embeddings.
    print(f"Loading gene embeddings from {embedding_path}...")
    with open(embedding_path, "rb") as f:
        gene_emb_map: Dict[str, np.ndarray] = pickle.load(f)

    # 2. Find the intersection of genes between the dataset and the backbone, then sort them.
    common_genes = sorted(list(set(gene_set).intersection(gene_emb_map.keys())))
    print(f"Found {len(common_genes)} common genes between the data and the backbone.")

    # 3. Create an ordered list of embeddings and a map from the new index to the original backbone index.
    gene_emb_ordered = []
    gene_to_backbone_idx = {}
    original_emb_keys = {gene: i for i, gene in enumerate(gene_emb_map.keys())}
    for i, gene in enumerate(common_genes):
        gene_emb_ordered.append(gene_emb_map[gene])
        gene_to_backbone_idx[i] = original_emb_keys[gene]

    gene_emb_ordered = np.array(gene_emb_ordered)

    # 4. Prepare the output directory and save the processed files.
    output_dir = Path(f"scLLM_weights/{backbone}/{data_name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "gene_emb_ordered.npy", gene_emb_ordered)
    with open(output_dir / "vocab_ordered.json", "w") as f:
        json.dump(common_genes, f)
    with open(output_dir / "gene2llm.pkl", "wb") as f:
        pickle.dump(gene_to_backbone_idx, f)

    return common_genes


def Get_Graph(
    pert_data: PertData, seed: int = 42, overlap: bool = False
) -> Tuple[None, None, Optional[Dict[int, int]]]:
    """
    Initializes node mappings for genes and perturbations within the PertData object.

    **Note**: This function has significant **side effects** as it modifies the `pert_data`
    object in-place. Despite its name, it does not create or return a graph but prepares
    the necessary index mappings for later graph construction.

    ## Args
    **pert_data**: The `PertData` object to be processed (modified in-place).
    **seed**: A random seed (currently unused in this function).
    **overlap**: If `True`, aligns perturbation gene indices with the main gene vocabulary.
                 This is for models where perturbations are a subset of all gene nodes.

    ## Returns
    A tuple `(edge_index, edge_weight, pert_reindex)`. `edge_index` and `edge_weight`
    are always `None`. `pert_reindex` is a dictionary mapping original perturbation
    indices to new indices if `overlap` is `True`.
    """
    if not hasattr(pert_data.adata.var, "gene_name"):
        pert_data.adata.var["gene_name"] = pert_data.adata.var.index

    # Create a mapping from all gene names to a unique integer index.
    gene_set = pert_data.adata.var.gene_name.tolist()
    pert_data.nodes_num = len(gene_set)
    pert_data.node_map = {gene: i for i, gene in enumerate(gene_set)}

    pert_set = pert_data.pert_names.tolist()
    pert_reindex = None

    if overlap:
        print("Aligning perturbation genes with the main gene vocabulary...")
        # Map original perturbation indices to their corresponding index in the main `gene_set`.
        pert_reindex = {i: pert_data.node_map.get(gene) for i, gene in enumerate(pert_set)}
        pert_reindex[-1] = len(pert_data.node_map)  # Add a mapping for the control condition.

        # The set of perturbations is now the intersection of pert_set and gene_set.
        pert_set = sorted(list(set(pert_set).intersection(gene_set)))
        pert_data.node_map_pert = {gene: pert_data.node_map[gene] for gene in pert_set}
    else:
        # If not overlapping, perturbations get their own separate index mapping.
        pert_data.node_map_pert = {gene: i for i, gene in enumerate(pert_set)}

    pert_data.num_pert = len(pert_set)
    print(f"Found {pert_data.num_pert} unique perturbations.")

    # This function is a placeholder; graph construction happens elsewhere.
    return None, None, pert_reindex


def _prepare_norman_split(pert_data: PertData, seed: int) -> None:
    """Handles the specific data splitting logic for the 'norman' dataset."""
    split_file = Path(f"/mnt/sdb/BEI_DATA/{pert_data.dataset_name}/set2conditions_{seed}.pkl")

    if not split_file.exists():
        print(f"Creating new split for 'norman' dataset with seed {seed}...")
        adata = pert_data.adata
        conds = adata.obs["condition"].cat.remove_unused_categories().cat.categories.tolist()

        # Separate single-gene perturbations from two-gene combinations.
        single_pert = [c for c in conds if "ctrl" in c]
        double_pert = np.setdiff1d(conds, single_pert).tolist()

        # Split two-gene combinations into train, test, and validation sets.
        double_training = np.random.choice(
            double_pert, size=len(double_pert) // 2, replace=False
        ).tolist()
        double_test_val = np.setdiff1d(double_pert, double_training).tolist()
        double_test = np.random.choice(
            double_test_val, size=len(double_test_val) // 2, replace=False
        ).tolist()
        double_val = np.setdiff1d(double_test_val, double_test).tolist()

        set2conditions = {
            "train": single_pert + double_training,
            "test": double_test,
            "val": double_val,
        }
        with open(split_file, "wb") as f:
            pickle.dump(set2conditions, f)

    pert_data.prepare_split(split_dict_path=str(split_file), seed=seed, split="custom")


def LoadData(
    data_name: str,
    seed: int = 42,
    backbone: Optional[str] = None,
    gene_name_column: str = "highly_variable",
) -> PertData:
    """
    Loads and preprocesses single-cell perturbation data. 🧬

    This function manages two main workflows:
    1.  **With Backbone**: If a `backbone` model is specified and the data hasn't been
        processed for it, this function filters the dataset's genes to match the
        backbone's vocabulary and saves a new processed `PertData` object.
    2.  **Standard**: If no `backbone` is given or the data is already processed,
        it loads the dataset directly.

    It also handles creating train/validation/test splits, with special logic for the
    'norman' dataset.

    ## Args
    **data_name**: The name of the dataset to load (e.g., "norman").
    **seed**: The random seed used for data splitting.
    **backbone**: The name of the pre-trained backbone model to align genes with.
    **gene_name_column**: The column in `adata.var` that contains the gene names.

    ## Returns
    The loaded and processed `PertData` object.
    """
    processed_path = Path(f"scLLM_weights/{backbone}/pca/{data_name}/processed")

    if backbone and not processed_path.is_dir():
        # --- Preprocessing Workflow (with Backbone) ---
        print(f"Processing data '{data_name}' for backbone '{backbone}'...")
        pert_data = PertData("/mnt/sdb/BEI_DATA/")
        pert_data.load(data_name=data_name)

        # Ensure required metadata columns exist.
        if "gene_name" not in pert_data.adata.var.columns:
            pert_data.adata.var["gene_name"] = pert_data.adata.var.index
        if "cell_type" not in pert_data.adata.obs.columns:
            pert_data.adata.obs["cell_type"] = pert_data.adata.obs["cell_line"]

        # Filter the gene set to match the backbone's vocabulary.
        gene_set = Gene_filter(
            gene_set=pert_data.adata.var.gene_name.tolist(),
            backbone=backbone,
            data_name=data_name,
        )

        # Filter the AnnData object to keep only common genes, removing duplicates.
        adata = pert_data.adata
        adata = adata[:, ~adata.var.index.duplicated()]
        adata.var.set_index("gene_name", inplace=True)
        adata = adata[:, gene_set].copy()

        # Create and save a new, processed PertData object.
        print("Generating new processed data file...")
        pert_data = PertData(data_path=str(processed_path.parent.parent))
        pert_data.new_data_process(
            dataset_name=data_name, adata=adata, skip_calc_de=True
        )
    else:
        # --- Standard Loading Workflow ---
        print(f"Loading data '{data_name}'...")
        pert_data = PertData("/mnt/sdb/BEI_DATA/")
        pert_data.load(data_name=data_name)

    # --- Data Splitting ---
    if data_name == "norman":
        _prepare_norman_split(pert_data, seed)
    else:
        pert_data.prepare_split(split="simulation", seed=seed)

    pert_data.dataset_name = data_name
    return pert_data