import torch
from .dataset import (OCTDataset, get_dataloader, get_default_transforms,
                      PrecomputedDataset, get_precomputed_dataloader)
from .task_names import MT10_TASK_NAMES, MT50_TASK_NAMES


def custom_collate_fn(batch):
    """Custom collate: keeps task_descriptions as list of strings."""
    image_seq_view1 = torch.stack([item[0] for item in batch])
    image_seq_view2 = torch.stack([item[1] for item in batch])
    state_seq = torch.stack([item[2] for item in batch])
    action_seq = torch.stack([item[3] for item in batch])
    task_descriptions = [item[4] for item in batch]
    return image_seq_view1, image_seq_view2, state_seq, action_seq, task_descriptions


__all__ = [
    'OCTDataset', 'get_dataloader', 'get_default_transforms',
    'PrecomputedDataset', 'get_precomputed_dataloader',
    'custom_collate_fn',
    'MT10_TASK_NAMES', 'MT50_TASK_NAMES',
]
