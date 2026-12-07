"""
Training utilities: seeding, checkpointing, metrics, experiment naming.
"""
import torch
import torch.nn as nn
import numpy as np
import os
import json
import logging
from typing import Dict, Any


# ---------------------------------------------------------------
# Experiment naming
# ---------------------------------------------------------------
def get_experiment_name(config: dict) -> str:
    """
    Build a unique, human-readable experiment name from config.

    Format: {token_type}_{ortho_method}
    Examples:
        orthogonal_hard
        concat_none
        sequential_none
        sum_noorth_none
        orthogonal_soft
        orthogonal_hard_soft
    """
    token_type = config['token_type']
    ortho_method = config['ortho_method']
    return f"{token_type}_{ortho_method}"


def get_checkpoint_dir(config: dict) -> str:
    """Return checkpoint directory for this experiment."""
    base = config.get('output_dir', './outputs')
    exp_name = get_experiment_name(config)
    benchmark = config.get('benchmark', 'mt10_original')
    return os.path.join(base, benchmark, exp_name, "checkpoints")


def get_log_dir(config: dict) -> str:
    """Return log directory for this experiment."""
    base = config.get('output_dir', './outputs')
    exp_name = get_experiment_name(config)
    benchmark = config.get('benchmark', 'mt10_original')
    return os.path.join(base, benchmark, exp_name, "logs")


# ---------------------------------------------------------------
# Logging
# ---------------------------------------------------------------
def setup_logger(config: dict) -> logging.Logger:
    """
    Set up file + console logger.
    Log file: {log_dir}/train.log
    """
    log_dir = get_log_dir(config)
    os.makedirs(log_dir, exist_ok=True)

    exp_name = get_experiment_name(config)
    logger = logging.getLogger(exp_name)
    logger.setLevel(logging.INFO)

    # avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "[%(asctime)s][%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    fh = logging.FileHandler(os.path.join(log_dir, "train.log"), mode='a')
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------
def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------
def save_checkpoint(model: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    config: dict,
                    extra: dict = None,
                    tag: str = None) -> str:
    """
    Save checkpoint to:
        {ckpt_dir}/{exp_name}_epoch_{epoch}.pth

    If tag is provided (e.g. "interrupted"):
        {ckpt_dir}/{exp_name}_epoch_{epoch}_interrupted.pth

    Checkpoint contents:
        epoch, model_state_dict, optimizer_state_dict, config,
        token_type, ortho_method, benchmark, and any extra info.
    """
    ckpt_dir = get_checkpoint_dir(config)
    os.makedirs(ckpt_dir, exist_ok=True)

    exp_name = get_experiment_name(config)
    if tag:
        filename = f"{exp_name}_epoch_{epoch}_{tag}.pth"
    else:
        filename = f"{exp_name}_epoch_{epoch}.pth"
    path = os.path.join(ckpt_dir, filename)

    payload = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'experiment_name': exp_name,
        'token_type': config['token_type'],
        'ortho_method': config['ortho_method'],
        'benchmark': config.get('benchmark', 'mt10_original'),
    }
    if extra:
        payload.update(extra)

    torch.save(payload, path)
    return path


def load_checkpoint(path: str, device: str = 'cuda'):
    """Load checkpoint and return the full dict."""
    return torch.load(path, map_location=device)


# ---------------------------------------------------------------
# Gradient norm
# ---------------------------------------------------------------
def calculate_gradient_norm(model: nn.Module) -> float:
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    def __init__(self):
        self.meters: Dict[str, AverageMeter] = {}

    def reset(self):
        for m in self.meters.values():
            m.reset()

    def update(self, **kwargs):
        for name, value in kwargs.items():
            if name not in self.meters:
                self.meters[name] = AverageMeter()
            self.meters[name].update(value)

    def get_averages(self) -> Dict[str, float]:
        return {k: m.avg for k, m in self.meters.items()}

    def summary_str(self) -> str:
        parts = [f"{k}={m.avg:.6f}" for k, m in self.meters.items()]
        return " | ".join(parts)
