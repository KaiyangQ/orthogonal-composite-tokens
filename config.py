"""
Experiment configurations for Orthogonal Composite Tokens (OCT).

All experiments use precomputed frozen encoder features (ResNet-18 ImageNet + CLIP).
All experiments share the same Transformer architecture (1024d, 6 layers, 8 heads).
The only independent variable is token construction (token_type + ortho_method).

Usage:
    python train.py --experiment orthogonal_hard
    python train.py --experiment all          # run all experiments sequentially
    python train.py --experiment ablation1    # Token representation comparison
    python train.py --experiment ablation2    # Orthogonality method comparison
"""
import os

import torch
from data.task_names import MT10_TASK_NAMES, MT50_TASK_NAMES


# ---------------------------------------------------------------
# Paths (override with environment variables)
# ---------------------------------------------------------------
DATA_ROOTS = {
    "mt10": os.environ.get("METAWORLD_MT10_ROOT", "./datasets/metaworld10"),
    "mt50": os.environ.get("METAWORLD_MT50_ROOT", "./datasets/metaworld50"),
}
OUTPUT_DIR = os.environ.get("OCT_OUTPUT_DIR", "./outputs")


# ---------------------------------------------------------------
# Shared base config
# ---------------------------------------------------------------
BASE_CONFIG = {
    "seed": 42,

    # Data
    "image_size": 128,
    "data_root": None,  # set per benchmark in get_config()
    "view1_dir_name": "corner",
    "view2_dir_name": "gripperPOV",
    "num_workers": 8,

    # Modality dimensions (raw encoder outputs, frozen)
    "vision_feature_dim": 512,    # ResNet-18 output per view
    "text_feature_dim": 512,      # CLIP ViT-B/32 output
    "state_dim": 39,              # MetaWorld obs dim
    "action_dim": 4,              # [dx, dy, dz, gripper]

    # Composite token
    "token_dim": 1024,            # all methods use 1024d tokens

    # Sequence
    "history_horizon": 5,
    "action_horizon": 8,

    # Transformer (identical for all methods)
    "transformer_layers": 6,
    "transformer_heads": 8,
    "transformer_dropout": 0.1,

    # Training
    "batch_size": 64,
    "learning_rate": 1e-4,
    "weight_decay": 1e-6,
    "gradient_clip_val": 1.0,
    "num_epochs": 200,
    "save_every": 50,
    "ortho_loss_weight": 0.01,
    "ortho_warmup_epochs": 0,       # 0 = no warmup (default for all)

    # Paths
    "output_dir": OUTPUT_DIR,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


# ---------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------
EXPERIMENTS = {
    # ===== Ablation 1: Token Representation =====
    "orthogonal_hard": {
        "token_type": "orthogonal",
        "ortho_method": "hard",
    },
    "concat_none": {
        "token_type": "concat",
        "ortho_method": "none",
    },
    "sequential_none": {
        "token_type": "sequential",
        "ortho_method": "none",
    },
    "sum_noorth_none": {
        "token_type": "sum_noorth",
        "ortho_method": "none",
    },

    # ===== Ablation 2: Orthogonality Method =====
    "orthogonal_soft": {
        "token_type": "orthogonal",
        "ortho_method": "soft",
    },
    "orthogonal_hard_soft": {
        "token_type": "orthogonal",
        "ortho_method": "hard_soft",
    },
}

# Named groups
ABLATION1_EXPERIMENTS = [
    "concat_none", "sequential_none", "sum_noorth_none", "orthogonal_hard",
]
ABLATION2_EXPERIMENTS = [
    "sum_noorth_none", "orthogonal_soft", "orthogonal_hard", "orthogonal_hard_soft",
]
ALL_EXPERIMENTS = list(EXPERIMENTS.keys())

# Modality dropout ablation — same 3 core methods, trained with random modality zeroing
DROPOUT_EXPERIMENTS = [
    "orthogonal_soft",   # OCT (our method)
    "concat_none",       # Baseline
    "sequential_none",   # Baseline
]


# ---------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------
def get_config(experiment_name: str, benchmark: str = "mt10") -> dict:
    """
    Build a complete config dict for a given experiment.

    Args:
        experiment_name: key in EXPERIMENTS (e.g. "orthogonal_hard")
        benchmark: "mt10" or "mt50"

    Returns:
        Complete config dict ready for trainer.
    """
    if experiment_name not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment '{experiment_name}'. "
            f"Available: {list(EXPERIMENTS.keys())}"
        )

    config = dict(BASE_CONFIG)
    config.update(EXPERIMENTS[experiment_name])
    config['benchmark'] = benchmark

    if benchmark == "mt10":
        config['task_names'] = MT10_TASK_NAMES
    elif benchmark == "mt50":
        config['task_names'] = MT50_TASK_NAMES
    else:
        raise ValueError(f"Unknown benchmark '{benchmark}', use 'mt10' or 'mt50'")
    config['data_root'] = DATA_ROOTS[benchmark]

    # Ortho warmup: only for orthogonal_soft on MT50 (full 50 tasks)
    # Prevents initial ortho_loss explosion from corrupting early training
    if config['ortho_method'] == 'soft' and benchmark == 'mt50':
        config['ortho_warmup_epochs'] = 20

    return config


def list_experiments():
    """Print all available experiments."""
    print("Available experiments:")
    print("-" * 60)
    for name, params in EXPERIMENTS.items():
        print(f"  {name:25s}  token={params['token_type']:12s}  "
              f"ortho={params['ortho_method']}")
    print("-" * 60)
    print(f"Ablation 1 (token repr): {ABLATION1_EXPERIMENTS}")
    print(f"Ablation 2 (ortho method): {ABLATION2_EXPERIMENTS}")
