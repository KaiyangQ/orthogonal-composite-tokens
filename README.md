# Orthogonal Composite Tokens (OCT)

Code for the IROS 2026 paper

> **Orthogonal Composite Tokens: Geometric Noise Isolation for Robust Multimodal Robot Manipulation**
> Kaiyang Qian, Xinmin Fang, L. Tao, Zhengxiong Li. IEEE/RSJ IROS 2026.

OCT fuses four modalities (task text, a corner camera, a gripper camera, and
proprioceptive state) into **one token per timestep**. Each modality is
projected into the token space and the projections are summed; a soft
orthogonality penalty keeps the modality subspaces approximately decoupled, so
noise in one sensor, or the loss of one sensor, stays confined to its own
subspace instead of corrupting the whole token.

This repository contains the training and evaluation code for the six token
construction methods compared in the paper, the two robustness protocols
(modality dropout and feature-space noise injection), and the analysis scripts
behind the reported confidence intervals and the subspace cross-correlation
figure.

## Methods

All methods share the same Transformer policy (1024-d tokens, 6 layers,
8 heads) and the same frozen input features. Only the token construction
differs.

| Name in the paper | `--experiment`         | Tokens per timestep |
|-------------------|------------------------|---------------------|
| OCT (ours, soft)  | `orthogonal_soft`      | 1                   |
| Concat            | `concat_none`          | 1                   |
| Sequential        | `sequential_none`      | 4                   |
| Sum-NoOrth        | `sum_noorth_none`      | 1                   |
| Hard              | `orthogonal_hard`      | 1                   |
| Hard+Soft         | `orthogonal_hard_soft` | 1                   |

## Repository layout

```
config.py                 experiment definitions and shared hyperparameters
train.py                  training entry point
precompute_features.py    one-off extraction of frozen ResNet-18 / CLIP features
models/                   composite token encoder, Transformer policy, encoders
training/                 trainer
evaluation/               MetaWorld rollout evaluator, dropout and noise protocols
data/                     dataset classes and task lists
analysis/                 Wilson confidence intervals, subspace cross-correlation
utils/                    checkpointing, logging, seeding
```

## Setup

```bash
pip install -r requirements.txt
```

Evaluation uses MetaWorld 3.0.0 with MuJoCo. On a headless machine set
`MUJOCO_GL=egl`.

## Data

Demonstrations are not included in this repository. The paper uses expert
demonstrations collected with MetaWorld's built-in scripted policies
(50 episodes per task), stored as:

```
<data_root>/<task-name>/<episode>/
    corner/*.png        corner camera frames, 128x128
    gripperPOV/*.png    gripper camera frames, 128x128
    actions.pkl         (T, 4)  end-effector displacement + gripper command
    obs.pkl             (T, 39) proprioceptive state
```

Point the code at your data and output locations with environment variables:

```bash
export METAWORLD_MT10_ROOT=/path/to/metaworld10
export METAWORLD_MT50_ROOT=/path/to/metaworld50
export OCT_OUTPUT_DIR=/path/to/outputs      # default: ./outputs
```

Then extract the frozen encoder features once per benchmark:

```bash
python precompute_features.py --benchmark mt10
python precompute_features.py --benchmark mt50
```

## Training

```bash
# All six methods on MT10 with all demonstrations
python train.py --experiment all --benchmark mt10

# Data fractions used in the paper: 0.1, 0.2, 0.8 (and 1.0 above)
python train.py --experiment all --benchmark mt10 --data_fraction 0.2

# Modality dropout augmentation comparison (OCT, Concat, Sequential)
python train.py --experiment ablation_dropout --benchmark mt10 --data_fraction 0.2 --mod_dropout 0.15

# MT50, 10 demonstrations per task
python train.py --experiment orthogonal_soft --benchmark mt50 --data_fraction 0.2
```

`python train.py --list` prints the available experiments. Checkpoints are
written to `<output_dir>/<benchmark>/<experiment>/checkpoints/`.

## Evaluation

```bash
CKPT=outputs/mt10_frac20/orthogonal_soft/checkpoints/orthogonal_soft_epoch_200.pth

# Clean
python -m evaluation.evaluator --checkpoint $CKPT

# Modality dropout: zero one modality's features at evaluation time
python -m evaluation.evaluator --checkpoint $CKPT --drop_modality vis1
python -m evaluation.evaluator --checkpoint $CKPT --drop_modality vis2

# Noise injection: e + alpha * ||e|| * N(0, I) on one modality's features
python -m evaluation.evaluator --checkpoint $CKPT --noise_modality vis1 --noise_alpha 0.1,0.3,0.5,1.0
```

`vis1` is the corner camera and `vis2` is the gripper camera. Each run
evaluates 50 episodes per task by default and writes a JSON file next to the
checkpoint.

For the MT50 experiment, the paper reports the 10 tasks listed in
`data/task_names.py` as `MT50_REPORTED10_TASK_NAMES`. To evaluate only those
tasks on an MT50 checkpoint:

```bash
python -m evaluation.evaluator --checkpoint <mt50 checkpoint> --tasks 14,17,20,21,24,33,38,44,45,49
```

## Analysis

```bash
# 95% Wilson confidence intervals for the tables
python analysis/compute_ci.py --dir outputs --paper

# Cross-correlation between modality subspaces
python -m analysis.orthogonality_heatmap --checkpoint_dir outputs/mt10_frac20
```

## Citation

```bibtex
@inproceedings{qian2026oct,
  title     = {Orthogonal Composite Tokens: Geometric Noise Isolation for Robust Multimodal Robot Manipulation},
  author    = {Qian, Kaiyang and Fang, Xinmin and Tao, L. and Li, Zhengxiong},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026}
}
```
