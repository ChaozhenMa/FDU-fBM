import torch
import numpy as np
import random
from torch.utils.data import DataLoader


def seed_worker(worker_id):
    """Initialize Python and NumPy from the PyTorch worker seed."""

    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(dataset, batch_size, is_train=True, num_workers=4, global_seed=42):
    """Shuffle only for training and seed the data loader generator."""

    g = torch.Generator()
    g.manual_seed(global_seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        worker_init_fn=seed_worker if is_train else None,
        generator=g,
        drop_last=is_train,
        pin_memory=torch.cuda.is_available()
    )
    return loader
