import sys, os, pickle, copy
sys.path.append("..")

import argparse
import scanpy as sc
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

from scperturb import *
from gears.data_utils import rank_genes_groups_by_cov
from utils import Nomalize_Pert, Safe_X
import setproctitle

setproctitle.setproctitle(f"preprocess.py")

# Fix the seed for reproducibility
np.random.seed(3407)

parser = argparse.ArgumentParser()
parser.add_argument("--file", type=str, default="data/NormanWeissman2019_filtered.h5ad")
parser.add_argument("--sample", type=int, default=None)
parser.add_argument("--dataset", type=bool, default="NormanWeissman2019_filtered.h5ad")
parser.add_argument("--dataset_name", type=str, default="norman")
parser.add_argument("--use_hvg", type=bool, default=True)
args = parser.parse_args()

#  Step 1: Split like the GEARS
split = "custom"
split_dict_path = (
    "data/norman/set2conditions_3407.pkl"
)
perts = pickle.load(open(split_dict_path, "rb"))

# Step 2: Normalize Perturbation Names in a unified form
new_p, pert_gene = Nomalize_Pert(
    perts["train"] + perts["val"] + perts["test"],
    split_old="+",
    split_new="+",
    return_pert_type=True,
)
perts["train"] = [new_p[p] for p in perts["train"]]
perts["val"] = [new_p[p] for p in perts["val"]]
perts["test"] = [new_p[p] for p in perts["test"]]

# Step 3: Read the data
adata = sc.read_h5ad(args.file)
# replace control with ctrl in adata.obs['perturbation']
adata.obs['perturbation'] = adata.obs['perturbation'].str.replace('control', 'ctrl')
print('The shape of the data is: ', adata.shape)

# Step 4: Process the data
if "processed" in adata.uns.keys():
    print("The dataset is already processed. Skipping processing...")
    # Subsample the data to cacluate e_distance ################
    if args.sample is None:
        args.sample = adata.obs.perturbation.value_counts().min()
    else:
        print("Sample:", args.sample)
        # high class imbalance
        adata = equal_subsampling(adata, "perturbation", N_min=args.sample)
        # scperturb_data = adata
else:
    print("Processing the dataset...")
    adata.layers["counts"] = adata.X.copy()

    # Step 4.1: Preporcess ##############################################
    sc.pp.filter_cells(adata, min_counts=1000)
    sc.pp.normalize_per_cell(adata)
    sc.pp.filter_genes(adata, min_cells=50)
    sc.pp.log1p(adata)

    new_p = Nomalize_Pert(adata.obs.perturbation.unique())
    adata.obs["perturbation"] = adata.obs.perturbation.map(lambda x: new_p[x])
    adata.obs["condition"] = adata.obs.perturbation

    # Step 4.2: Select highly variable genes
    scperturb_data = copy.deepcopy(adata)
    n_var_max = 2000  # max total features to select
    sc.pp.highly_variable_genes(
        scperturb_data,
        n_top_genes=n_var_max,
        subset=False,
        flavor="seurat_v3",
        layer="counts",
    )

    # Step 4.3: Preserve the data for PCA
    X = sc.AnnData(scperturb_data.X, var=scperturb_data.var)

    # Step 4.4: Calculate the DEGs
    # Save the highly variable genes & perturbed genes
    filter_genes = (
        scperturb_data.var.highly_variable
        | scperturb_data.var.index.isin(pert_gene)
    )
    print("Number of genes:", (filter_genes.sum()))

    scperturb_data = scperturb_data[:, filter_genes]
    scperturb_data.obs.loc[:, "condition_name"] = scperturb_data.obs.apply(
        lambda x: "_".join([x.cell_line, x.perturbation]), axis=1
    )
    rank_genes_groups_by_cov(
        scperturb_data,
        groupby="condition_name",
        covariate="cell_line",
        control_group="ctrl",
        n_genes=len(scperturb_data.var),
        key_added="rank_genes_groups_cov_all",
    )

    # Step 4.5: Subsample the data to cacluate e_distance
    if args.sample is None:
        args.sample = adata.obs.perturbation.value_counts().min()
    print("Sample:", args.sample)
    # Balance the data
    adata = equal_subsampling(adata, "perturbation", N_min=args.sample)

    X = X[:, adata.var.index]

    # Step 4.6: Split the data according to perts['train']
    for p in perts["train"]:
        if p not in adata.obs.perturbation.unique():
            print("Warning: {} not in train_adata".format(p))
    train_adata = adata[adata.obs.perturbation.isin(perts["train"])]

    for p in perts["val"]:
        if p not in adata.obs.perturbation.unique():
            print("Warning: {} not in val_adata".format(p))
    val_adata = adata[adata.obs.perturbation.isin(perts["val"])]

    for p in perts["test"]:
        if p not in adata.obs.perturbation.unique():
            print("Warning: {} not in test_adata".format(p))
    test_adata = adata[adata.obs.perturbation.isin(perts["test"])]

    # Step 4.7: PCA
    if args.use_hvg:
        pca = PCA(n_components=10)
        pca_data = Safe_X(train_adata[:, filter_genes])
        train_adata.obsm["X_pca"] = pca.fit_transform(pca_data)
        val_adata.obsm["X_pca"] = pca.transform(Safe_X(val_adata[:, filter_genes]))
        test_adata.obsm["X_pca"] = pca.transform(Safe_X(test_adata[:, filter_genes]))
        X.obsm["X_pca"] = pca.transform(Safe_X(X[:, filter_genes]))
    else:
        pca_data = Safe_X(train_adata)
        pca = PCA(n_components=10)
        train_adata.obsm["X_pca"] = pca.fit_transform(pca_data)
        val_adata.obsm["X_pca"] = pca.transform(Safe_X(val_adata))
        test_adata.obsm["X_pca"] = pca.transform(Safe_X(test_adata))
        X.obsm["X_pca"] = pca.transform(Safe_X(X))

    # new adata is used for calculating the scPerturb, since E-distance is calculated on pca space
    new_adata = sc.concat([train_adata, val_adata, test_adata])
    if args.use_hvg:
        new_adata = new_adata[:, filter_genes]
    
    # save the pca information, note scperturb_data is the dataset used for training PRESCRIBE
    scperturb_data.uns["pca_mean"] = pca.mean_
    scperturb_data.uns["pca_components"] = pca.components_
    scperturb_data.obsm["X_pca"] = X.obsm["X_pca"]
    scperturb_data.uns["processed"] = True
    adata = new_adata

    # Save the processed data
    if not os.path.exists(f"data/{args.dataset_name}"):
        os.makedirs(f"data/{args.dataset_name}")
    print(f"Saving data to data/{args.dataset_name}/perturb_processed.h5ad")
    # Data used to calculate E-distance
    scperturb_data.write(
        f"data/{args.dataset_name}/perturb_processed.h5ad".format(args.dataset_name)
    )
    # Data used to calculate E-distance
    adata.write(f"data/{args.dataset_name}/perturb_e_distance.h5ad".format(args.dataset_name))
    print("Processing done!")

# Step 5: Calculate E-distance #########################################################
total_cells = adata.obs.perturbation.value_counts().iloc[
    0
]  # number of cells per group

total_counts = np.sum(adata.X > 0)

control = "ctrl"
groupby = "condition"

sigs = {}
deltas = {}
tests = {}
ncells = {}

n = 1.0
adata.obs["ncells"] = adata.X.sum(1)
ncells[n] = adata.obs[groupby].value_counts()
# sc.pp.pca(adata, use_highly_variable=False)

deltas[n] = onesided_pca_distances(
    adata, obs_key=groupby, control=control, verbose=False, n_jobs=4
)  # THIS THROWS AN ERROR
# Found array with 0 sample(s) (shape=(0, 10)) while a minimum of 1 is required by check_pairwise_arrays.
sigs[n] = self_pca_distances(adata, groupby, verbose=False)
# E-test
tests[n] = etest(adata, groupby, control=control, runs=10000, n_jobs=4, alpha=0.05)
print("E-test done !")

# merge results
sdf = pd.concat(
    [pd.concat(tests), pd.concat(deltas), pd.concat(sigs), pd.concat(ncells)],
    axis=1,
).reset_index()

sdf.columns = [
    "n",
    groupby,
    "edist",
    "pvalue",
    "significant",
    "pvalue_adj",
    "significant_adj",
    "delta",
    "sigma",
    "ncells",
]
sdf["significant_adj"][sdf[groupby] == control] = "control"

# annotate newly insignificant
sdf["significant_adj_new"] = sdf["significant_adj"]
for g in sdf.condition.unique():
    if (
        sdf["significant_adj"][(sdf[groupby] == g) & (sdf["n"] == 1)].iloc[0]
        == True
    ):
        sdf["significant_adj_new"][
            (sdf[groupby] == g) & (sdf["significant_adj"] == False)
        ] = "False (lost)"
    elif (
        sdf["significant_adj"][(sdf[groupby] == g) & (sdf["n"] == 1)].iloc[0]
        == False
    ):
        sdf["significant_adj_new"][
            (sdf.condition == g) & (sdf["significant_adj"] == True)
        ] = "True (gained)"

print(sdf.head())
########################################################################################

# Step 6: Save E-distance to data
train_gene = perts["train"]
y_n = {}
y_s = {}
y_d = {}
for p in scperturb_data.obs.condition.unique():
    if p not in sdf.condition.values:
        print("Warning: {} not in sdf".format(p))
        # Remove the perturbation from the data
        scperturb_data = scperturb_data[scperturb_data.obs.condition != p]
        continue
    y_n[p] = sdf[sdf.condition == p].edist.values[0]
    y_s[p] = sdf[sdf.condition == p].sigma.values[0]
    y_d[p] = sdf[sdf.condition == p].delta.values[0]
scperturb_data.uns["y_n"] = y_n
scperturb_data.uns["y_s"] = y_s
scperturb_data.uns["y_d"] = y_d
print(f"Saving data to data/{args.dataset_name}/perturb_processed.h5ad")
scperturb_data.write_h5ad(f"data/{args.dataset_name}/perturb_processed.h5ad")
print(scperturb_data)

# Step 7: Extract the mean of control group as prior
ctrl = scperturb_data[scperturb_data.obs.condition == 'ctrl']
ctrl_pca = ctrl.obsm['X_pca']
ctrl_pca_mean = ctrl_pca.mean(axis=0)
ctrl_pca_cov = np.cov(ctrl_pca, rowvar=False)

if not os.path.exists(f'data/{args.dataset_name}/data_pyg'):
    os.makedirs(f'data/{args.dataset_name}/data_pyg')
np.save(f'data/{args.dataset_name}/data_pyg/mean.npy', ctrl_pca_mean)
np.save(f'data/{args.dataset_name}/data_pyg/cov.npy', ctrl_pca_cov)

# Step 8: Save the E-distance to csv
if args.use_hvg:
    add_name = "hvg"

if not os.path.exists(f"data/{args.dataset_name}"):
    os.makedirs(f"data/{args.dataset_name}")

sdf.to_csv(
    f"data/{args.dataset_name}/{args.sample}_effect_of_ncells_{args.dataset_name}_filtered_tables_{add_name}.csv",
    index=False,
)