import pickle
from typing import List, Optional

import numpy as np
import torch
from torch import nn


class Encoder(nn.Module):
    """
    Encodes genetic perturbation information into a latent space representation.

    This module processes control cell data and a list of perturbations (single or
    combined) to produce a single latent vector for each sample. It can operate
    with either a pre-trained backbone for gene embeddings or learn them from scratch.
    """

    def __init__(
        self,
        latent_dim: int,
        backbone: Optional[str] = None,
        pert_num: int = 10,
        pert_dim: int = 512,
        hidden_dim: int = 256,
    ):
        """
        Args:
            latent_dim: The dimensionality of the final output latent space.
            backbone: The name of the pre-trained backbone to load gene embeddings from.
                      If None, embeddings are learned from scratch.
            pert_num: The number of possible perturbations (genes). Used when not
                      loading from a backbone.
            pert_dim: The dimensionality of the raw perturbation embeddings.
            hidden_dim: The dimensionality of the internal hidden layers.
        """
        super().__init__()
        
        if pert_dim is None:
            pert_dim = hidden_dim

        # --- Perturbation Embedding Layer (f11) ---
        if backbone is not None:
            # Load pre-trained gene embeddings from the specified backbone
            with open(f'scLLM_weights/{backbone}/embedding.pkl', 'rb') as f:
                gene_emb_map = pickle.load(f)
            
            # Create a mapping from gene name to a unique index
            self.pert2id = {gene: i for i, gene in enumerate(gene_emb_map)}
            current_size = len(self.pert2id)
            
            # Add a 'ctrl' token for padding single perturbations
            self.pert2id['ctrl'] = current_size
            
            # Prepare embedding weights
            gene_emb_weights = np.array([gene_emb_map[gene] for gene in self.pert2id if gene != 'ctrl'])
            pert_dim = gene_emb_weights.shape[1]

            # Initialize the embedding layer
            self.f11 = nn.Embedding(
                num_embeddings=current_size + 1,
                embedding_dim=pert_dim,
                padding_idx=current_size
            )
            # Load pre-trained weights and set 'ctrl' embedding to zeros
            self.f11.weight.data[:current_size] = torch.from_numpy(gene_emb_weights)
            self.f11.weight.data[current_size] = torch.zeros(pert_dim)
            
            # Freeze the embedding layer weights
            self.f11.weight.requires_grad = False
        else:
            # Initialize a trainable embedding layer from scratch
            self.f11 = nn.Embedding(
                num_embeddings=pert_num + 1,
                embedding_dim=pert_dim,
                max_norm=True,
                padding_idx=pert_num
            )

        # --- Model Components ---
        self.f13 = nn.Linear(pert_dim, hidden_dim)  # Maps perturbation embedding to hidden space

        # Non-linear block for combining perturbation representations
        self.f2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Encoder for the control cell state (x)
        self.f12 = nn.Sequential(
            nn.Linear(pert_num, hidden_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        
        # Final output projection layer
        self.o1 = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        pert: List[str],
        num_graphs: Optional[int] = None,
        gene_ids: Optional[torch.Tensor] = None,
        value_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Performs the forward pass of the encoder.

        Args:
            x: Tensor representing the control cell states. Shape: (batch_size, pert_num).
            pert: A list of strings, where each string describes the perturbation(s)
                  for a sample (e.g., ["GENE_A", "GENE_B+GENE_C"]).
            num_graphs: Unused parameter, for API compatibility.
            gene_ids: Unused parameter, for API compatibility.
            value_labels: Unused parameter, for API compatibility.

        Returns:
            A tensor representing the latent space encoding of the perturbations.
            Shape: (batch_size, latent_dim).
        """
        device = self.f11.weight.device

        # 1. Encode the control cell state
        ctrl_emb = self.f12(x)  # Shape: (batch_size, hidden_dim)

        # 2. Parse perturbation strings and map to indices
        pert_indices = []
        for p_str in pert:
            p_list = p_str.split('+')
            # For single perturbations, pad with a 'ctrl' token
            if len(p_list) == 1:
                p_list.append('ctrl')
            pert_indices.append([self.pert2id[g] for g in p_list])

        # 3. Look up embeddings and combine with control
        # \boldsymbol{z}_i = f_{\alpha_1}(x_i) = f_{\alpha_{13}}(f_{\alpha_{11}}(x_i) + f_{\alpha_{12}}(\boldsymbol{c}))
        pert_indices_tensor = torch.tensor(pert_indices, device=device)
        pert_emb = self.f11(pert_indices_tensor)  # Shape: (batch_size, 2, pert_dim)
        pert_emb = self.f13(pert_emb) + ctrl_emb[:, None, :]  # Shape: (batch_size, 2, hidden_dim)

        # 4. Sum perturbations and apply non-linear combination (residual-style)
        # \boldsymbol{z}_i = f_{\alpha}(\boldsymbol{x}) = \sum_i f_{\alpha_1}(x_i) + f_{\alpha_2}\left(\sum_i f_{\alpha_1}(x_i)\right)
        summed_pert_emb = pert_emb.sum(dim=1)  # Shape: (batch_size, hidden_dim)
        combined_emb = summed_pert_emb + self.f2(summed_pert_emb)

        # 5. Project to the final latent space
        return self.o1(combined_emb)  # Shape: (batch_size, latent_dim)