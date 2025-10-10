from typing import List
import torch
from torch import nn
import numpy as np
import pickle


class Encoder(nn.Module):
    """
    Baseline Encoder
    """

    def __init__(
        self,
        latent_dim: int,  # Output dimension
        backbone: str = None,
        pert_num: int = 10,
        pert_dim: int = 512,
        hidden_dim: int=256,  # Hidden dimension

    ):
        super().__init__()
        if pert_dim is None:
            pert_dim = hidden_dim

        if backbone is not None:
            gene_emb = pickle.load(open(f'scLLM_weights/{backbone}/embedding.pkl', 'rb'))
            self.pert2id = {gene: i for i, gene in enumerate(gene_emb)}
            current_size = len(self.pert2id)
            gene_emb = np.array([gene_emb[gene] for gene in self.pert2id])
            self.pert2id['ctrl'] = len(self.pert2id)
            pert_dim = gene_emb.shape[1]
            # f_\alpha_11
            self.f11 = nn.Embedding(
                current_size + 1, pert_dim, padding_idx=current_size)
            self.f11.weight.data[:current_size] = torch.from_numpy(
                gene_emb)
            self.f11.weight.data[current_size] = torch.zeros(pert_dim) # "ctrl" set to zeros
            # Close the gradient
            self.f11.weight.requires_grad = False
        else:
            self.f11 = nn.Embedding(
                pert_num+1, pert_dim, max_norm=True, padding_idx=pert_num)

        self.f13 = nn.Linear(pert_dim, hidden_dim) # Map pert to hidden_dim

        self.f2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim*2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim*2, hidden_dim),
        )# Non-linear Combination

        self.f12 = nn.Sequential(
            nn.Linear(pert_num, hidden_dim*2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim*2, hidden_dim),
        ) # Encode Ctrl

        self.o1 = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim*2),
            nn.LeakyReLU(),
            nn.Linear(latent_dim*2, latent_dim),
        )


    def forward(self, 
                x: torch.Tensor, 
                pert: List[List[str]], 
                num_graphs: int = None, 
                gene_ids=None,
                value_labels=None) -> torch.Tensor:
        # ctrl uses padding pert mapping, double pert uses sum
        device = self.f11.weight.device
        ctrl = self.f12(x) # (batch_size, hidden_dim)

        new_pert_idx = []
        for p in pert:
            p = p.split('+')
            if len(p) == 1:
                p.append('ctrl')
            new_pert_idx.append([self.pert2id[g] for g in p])

        # \boldsymbol{z}_i = f_{\alpha_1}(x_i) = f_{\alpha_{13}}(f_{\alpha_{11}}(x_i) + f_{\alpha_{12}}(\boldsymbol{c}))
        pert_emb = self.f11(torch.tensor(new_pert_idx).to(device)) # (batch_size, pert_num, hidden_dim)
        pert_emb = self.f13(pert_emb) + ctrl[:, None,:]  # (batch_size, pert_num, hidden_dim)
        
        # \boldsymbol{z}_i = f_{\alpha}(\boldsymbol{x}) = \sum_i f_{\alpha_1}(x_i) + f_{\alpha_2}\left(\sum_i f_{\alpha_1}(x_i)\right)
        pert_emb = pert_emb.sum(1) + self.f2(pert_emb.sum(1))  # (batch_size, hidden_dim)
        return self.o1(pert_emb) # (batch_size, latent_dim)