from typing import Any, Dict, Optional

import lightning.pytorch as L
import torch
from torch.utils.data import DataLoader

# Assuming 'PertData' is a custom class that handles data loading.
# If you have the class definition, you can import it directly.
# from gears import PertData
PertData = Any


class PertDataModule(L.LightningDataModule):
    """
    A PyTorch Lightning DataModule that wraps a pre-configured `PertData` object.

    This module serves as a bridge between a custom data loading object (`pert_data`)
    and the PyTorch Lightning training ecosystem. It assumes that the `pert_data`
    object already contains the logic to create and provide the necessary dataloaders.
    """

    def __init__(
        self,
        pert_data: PertData,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
        batch_size: int = 1,
        pert_reindex: Optional[Dict] = None,
        backbone: Optional[str] = None,
        use_gene_ids: bool = True,
        save_path: Optional[str] = None,
        test_batch_size: Optional[int] = None,
        is_stratified: bool = False,
        use_prior: bool = False,
        resplit: bool = False,
        split_seed: int = 3407,
        seed: int = 3407,
    ):
        """
        ## Args
        **pert_data**: A pre-initialized data object that has a `get_dataloader` method.
        **edge_index**: Tensor containing graph edge connectivity information.
        **edge_weight**: Tensor containing edge weights for the graph.
        **batch_size**: The batch size for training and validation dataloaders.
        **pert_reindex**: A dictionary for re-indexing perturbations.
        **backbone**: The name of the backbone model being used.
        **use_gene_ids**: Flag to indicate whether to use gene IDs.
        **save_path**: Path for saving processed data.
        **test_batch_size**: The batch size for the test dataloader. If `None`, uses `batch_size`.
        **is_stratified**: Flag for stratified sampling.
        **use_prior**: Flag to indicate whether to use a prior.
        **resplit**: Flag to force a re-splitting of the data.
        **split_seed**: Random seed for data splitting if `resplit` is `True`.
        **seed**: General random seed.
        """
        super().__init__()
        # Save all parameters passed to __init__ as attributes.
        # This makes them accessible later, e.g., in other hooks, and is good practice.
        self.save_hyperparameters(ignore=['pert_data'])

        self.pert_data = pert_data
        self._train_loader: Optional[DataLoader] = None
        self._val_loader: Optional[DataLoader] = None
        self._test_loader: Optional[DataLoader] = None

        self._initialize_dataloaders()

    def _initialize_dataloaders(self) -> None:
        """
        Calls the external `pert_data` object to create and assign dataloaders.

        Note: In a typical LightningDataModule, this logic would be in the `setup` hook.
        It is placed here to match the original implementation's behavior, where
        dataloaders are available immediately after initialization.
        """
        print("Initializing dataloaders from the provided `pert_data` object...")
        try:
            # The external object is responsible for creating the dataloaders.
            self.pert_data.get_dataloader(
                batch_size=self.hparams.batch_size,
                test_batch_size=self.hparams.test_batch_size or self.hparams.batch_size,
            )
            dataloaders = self.pert_data.dataloader
            self._train_loader = dataloaders.get('train_loader')
            self._val_loader = dataloaders.get('val_loader')
            self._test_loader = dataloaders.get('test_loader')

        except Exception as e:
            # Catch specific exceptions instead of a bare `except:`.
            print(
                f"Warning: Failed to create dataloaders via `pert_data.get_dataloader`. "
                f"Dataloaders will be empty. Error: {e}"
            )
            # Ensure loaders are None if an error occurs.
            self._train_loader = None
            self._val_loader = None
            self._test_loader = None

    def train_dataloader(self) -> Optional[DataLoader]:
        """Returns the dataloader for the training set."""
        return self._train_loader

    def val_dataloader(self) -> Optional[DataLoader]:
        """Returns the dataloader for the validation set."""
        return self._val_loader

    def test_dataloader(self) -> Optional[DataLoader]:
        """Returns the dataloader for the test set."""
        return self._test_loader