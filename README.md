# PRESCRIBE 🐰
**PRE**dicting **S**ingle-**C**ell **R**esponses w**I**th **B**ayesian **E**stimation
***

> "To know what you know and what you do not know, that is true knowledge." — Confucius

When predicting how single cells will react to new drugs or genetic edits (unseen perturbations), this ancient wisdom is golden. A good model shouldn't just give you an answer; it should also tell you how confident it is in that answer.

-----

## ✨ What is PRESCRIBE?

When a model makes a prediction, uncertainty can arise from two main places:

1.  **Data Uncertainty:** The inherent randomness and noise in the biological data itself.
2.  **Model Uncertainty:** The model's "unfamiliarity" when it sees data that's different from what it was trained on.

**PRESCRIBE** is a framework designed to capture **both** types of uncertainty, rolling them into a single, unified score. This way, you know exactly when to trust a prediction and when to take it with a grain of salt.
<img width="2000" height="1256" alt="image" src="https://github.com/user-attachments/assets/12162679-2934-4398-959b-594d0e2cc676" />

Here's our model pipeline:

1.  **Map to Latent Space:** We first encode the complex input data into a simpler, lower-dimensional representation (the latent space).
2.  **Estimate Density:** We then estimate the density of this latent space. High-density areas represent familiar territory for the model, while low-density areas are where the model lacks evidence.
3.  **Decode Simply:** A weak, linear decoder translates the latent representation back into a prediction. We keep the decoder simple on purpose—this forces the latent space to be well-structured and meaningful.
4.  **Bayesian Update:** Finally, we combine the model's outputs with prior knowledge to produce the final prediction, complete with a robust uncertainty score.

We present a multivariate extension of the [*Natural Posterior Network*](https://github.com/borchero/natural-posterior-network) that has been specifically applied to challenges in single-cell biology. Our paper with the detailed methodology can be found [here](https://neurips.cc/virtual/2025/poster/119480).

-----

## 🚀 Getting Started: Installation

Let's get your environment set up and ready to go\!

```bash
# 1. Create a new conda environment
conda create -n prescribe python=3.10

# 2. Activate it
conda activate prescribe

# 3. Install PyTorch (ensure this matches your CUDA version if you have a GPU)
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121

# 4. Install the rest of the required packages
pip install -r requirements.txt

# 5. Install pyblaze without its dependencies
pip install pyblaze --no-deps
```

-----

## 📊 Data Preparation

Before we can work our magic, we need some data.

### 1\. Download the Demo Data

You can grab the demo dataset used in our paper from Zenodo.

```bash
# Navigate to the data directory
cd data/

# Download the main single-cell data file
wget -O NormanWeissman2019_filtered.h5ad "https://zenodo.org/records/13350497/files/NormanWeissman2019_filtered.h5ad?download=1"

# Download supplementary gene annotation files
wget -O gene2go_all.pkl "https://dataverse.harvard.edu/api/access/datafile/6153417"
wget -O essential_all_data_pert_genes.pkl "https://dataverse.harvard.edu/api/access/datafile/6934320"
```

### 2\. Get Gene Embeddings

We use pre-trained gene embeddings from scGPT. For your convenience, we've pre-calculated these for the demo data. Please download them from [this Google Drive link](https://drive.google.com/file/d/1hNZ80KvOVOPnIyLi5PLkY_qWW_ZR9II-/view?usp=drive_link) and place the file in the `data/` folder. We extract gene embeddings based on the methods in this [repository](https://github.com/const-ae/linear_perturbation_prediction-Paper/tree/main/benchmark/src). To experiment with other scLLMs, you can use this as a reference.

### 3\. Define Data Splits

We provide a default data split file at `data/norman/set2conditions_3407.pkl`. If you want to use your own custom train/validation/test splits, you can create a similar `.pkl` file and point to it during the run.

-----

## ⚡ Let's Run It\!

With your data in place, it's time for the fun part.

### Step 1: Preprocess the Data

This script will process the raw data and prepare it for training.

```bash
python Step1_preprocess.py
```

After running, your `data/norman/` directory should look something like this:

```
data
└── norman/
    ├── 📁 data_pyg/
    │   ├── 📄 cov.npy
    │   └── 📄 mean.npy
    ├── 📄 NormanWeissman2019_filtered.h5ad  # Original data
    ├── 📄 perturb_processed.h5ad          # Training data
    ├── 📄 set2conditions_3407.pkl         # Split file
    └── ... (other downloaded files)
```

### Step 2: Train the Model

Now, let's train PRESCRIBE\!

```bash
python Step2_train.py
```

Training checkpoints will be saved in the `Main/training/` directory.

```
📁 Main/
└── 📁 training/
    └── 📄 epoch=X-step=Y.ckpt
```

**Already have a trained model?** You can resume training or run inference by loading a checkpoint:

```bash
python Step3_test.py --load_from Main/training/epoch=X-step=Y.ckpt
```

All metric logs are saved to `test_results.txt`. Happy training\!

-----

## 🗺️ Code Architecture

Curious about how the code is organized? Here's a map to help you navigate the `src` directory.

```
└─src
    ├─data  # Dataloaders, samplers, and dataset definitions
    ├─distributions  # Bayesian update logic and distribution implementations
    ├─model  # PyTorch Lightning module for train/val/test steps
    └─nn  # The core neural network components
        │   loss.py  # Loss functions
        │   model.py  # The PRESCRIBE.forward() definition
        │   scaler.py  # Helper for scaling
        │
        ├─encoder  # Input encoder network
        ├─flow  # Normalizing flow for density estimation
        └─output  # Output decoder network
```

-----

## 💡 Pro Tips & Important Notes

A few things to keep in mind as you use PRESCRIBE:

  * **The Curse of Dimensionality is Real:** PRESCRIBE involves matrix inversions, which can become numerically unstable in very high-dimensional latent spaces. If you're getting `NaN`s, consider reducing the latent dimension.
  * **Keep Your Decoder Simple:** We intentionally use a simple (weak) linear decoder. This is a feature, not a bug\! It forces the model to learn a rich, meaningful structure in the latent space, which is crucial for our uncertainty estimation to work correctly.
  * **Working with Count Data?** If you're using raw count data (often modeled with a Negative Binomial distribution), you might get better results by replacing standard PCA with a learned encoder from a model like [*scVI*](https://docs.scvi-tools.org/en/stable/tutorials/notebooks/quick_start/api_overview.html). You can then run PRESCRIBE on that latent space.

---
## ✍️ Citing PRESCRIBE
```bibtex
@misc{cheng2025prescribepredictingsinglecellresponses, 
   title={PRESCRIBE: Predicting Single-Cell Responses with Bayesian Estimation},  
   author={Jiabei Cheng and Changxi Chi and Jingbo Zhou and Hongyi Xin and Jun Xia}, 
   year={2025}, 
   eprint={2510.07964}, 
   archivePrefix={arXiv}, 
   primaryClass={cs.LG}, 
   url={[https://arxiv.org/abs/2510.07964](https://arxiv.org/abs/2510.07964)},  
}
```
-----

## 🙏 Acknowledgements & Community

We stand on the shoulders of giants. Our deepest gratitude goes to the authors of [*NatPN*](https://github.com/borchero/natural-posterior-network) and [*GEARS*](https://github.com/snap-stanford/GEARS). Their excellent, open-source work was foundational to this project.

Have questions, ideas, or found a bug? Don't hesitate to **open an issue**\! We believe that open discussion and collaboration are what drive science forward. 😉


