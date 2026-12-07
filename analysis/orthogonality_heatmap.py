"""
Projection orthogonality heatmap visualization.

Extracts per-modality projection matrices from trained models and visualizes
pairwise orthogonality: ||P_i^T P_j||_F / (||P_i||_F ||P_j||_F).

OCT-Soft should show near-zero off-diagonal (Frobenius loss enforces orthogonality).
Concatenation and Sequential have no such constraint.

Usage:
    python -m analysis.orthogonality_heatmap --checkpoint_dir outputs/mt10_frac20
    python -m analysis.orthogonality_heatmap --checkpoint_dir outputs/mt10
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import argparse
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models import PrecomputedTokenPolicy


DISPLAY_NAMES = {
    'orthogonal_soft': 'OCT-Soft (Ours)',
    'concat_none': 'Concatenation',
    'sequential_none': 'Sequential',
}

MODALITY_NAMES = ['Text', 'Vis1', 'Vis2', 'State']

METHODS_TO_COMPARE = ['orthogonal_soft', 'concat_none', 'sequential_none']


# ------------------------------------------------------------------
# Projection matrix extraction
# ------------------------------------------------------------------
def extract_projection_matrices(model, method_name):
    """
    Extract the 4 per-modality projection matrices.

    For OCT-Soft:    proj_text / proj_vis1 / proj_vis2 / proj_state  (Linear 256->1024)
    For Concat:      fuse.weight sliced into 4 blocks of 256 columns  (effective projection)
    For Sequential:  seq_proj_text / seq_proj_vis1 / ...              (Linear 256->1024)

    Returns:
        dict {modality_name: numpy array (1024, 256)}
    """
    enc = model.token_encoder

    if method_name == 'orthogonal_soft':
        return {
            'Text':  enc.proj_text.weight.data.cpu().numpy(),
            'Vis1':  enc.proj_vis1.weight.data.cpu().numpy(),
            'Vis2':  enc.proj_vis2.weight.data.cpu().numpy(),
            'State': enc.proj_state.weight.data.cpu().numpy(),
        }

    elif method_name == 'concat_none':
        # fuse = Linear(1024, 1024), weight shape (1024, 1024)
        # input order: cat([e_text(256), e_vis1(256), e_vis2(256), e_state(256)])
        W = enc.fuse.weight.data.cpu().numpy()
        cd = enc.chord_dim
        return {
            'Text':  W[:, 0:cd],
            'Vis1':  W[:, cd:2*cd],
            'Vis2':  W[:, 2*cd:3*cd],
            'State': W[:, 3*cd:4*cd],
        }

    elif method_name == 'sequential_none':
        return {
            'Text':  enc.seq_proj_text.weight.data.cpu().numpy(),
            'Vis1':  enc.seq_proj_vis1.weight.data.cpu().numpy(),
            'Vis2':  enc.seq_proj_vis2.weight.data.cpu().numpy(),
            'State': enc.seq_proj_state.weight.data.cpu().numpy(),
        }

    else:
        raise ValueError(f"Unsupported method: {method_name}")


# ------------------------------------------------------------------
# Orthogonality computation
# ------------------------------------------------------------------
def compute_weight_orthogonality(projections):
    """
    Compute pairwise normalized Frobenius inner product:
        ||P_i^T P_j||_F / (||P_i||_F * ||P_j||_F)

    Returns:
        4x4 matrix, values in [0, 1].  0 = orthogonal, 1 = aligned.
    """
    n = len(MODALITY_NAMES)
    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            Pi = projections[MODALITY_NAMES[i]]
            Pj = projections[MODALITY_NAMES[j]]

            cross = Pi.T @ Pj                        # (256, 256)
            frob_cross = np.linalg.norm(cross, 'fro')
            frob_i = np.linalg.norm(Pi, 'fro')
            frob_j = np.linalg.norm(Pj, 'fro')

            matrix[i, j] = frob_cross / (frob_i * frob_j + 1e-8)

    return matrix


def off_diag_mean(matrix):
    """Mean of off-diagonal elements."""
    n = matrix.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return matrix[mask].mean()


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------
def plot_orthogonality_heatmaps(matrices, method_names, save_path):
    """3-panel heatmap: each panel shows 4x4 projection orthogonality for one method."""
    n = len(method_names)
    # Use gridspec for precise colorbar placement
    fig = plt.figure(figsize=(3.5 * n + 1.2, 3.5))
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.06], wspace=0.35)

    axes = [fig.add_subplot(gs[0, i]) for i in range(n)]
    cax = fig.add_subplot(gs[0, n])

    # Color scale: cap off-diagonal range, ignore large diagonals
    off_diag_vals = []
    for m in matrices.values():
        mask = ~np.eye(4, dtype=bool)
        off_diag_vals.extend(m[mask].tolist())
    vmin = 0.0
    # Cap at 0.10 so off-diagonal differences are visible
    vmax = max(0.10, np.ceil(max(off_diag_vals) * 20) / 20)

    im = None
    for idx, method in enumerate(method_names):
        ax = axes[idx]
        matrix = matrices[method]

        im = ax.imshow(matrix, cmap='RdYlBu_r', vmin=vmin, vmax=vmax,
                       aspect='equal', interpolation='nearest')

        # Annotate cells
        for i in range(4):
            for j in range(4):
                val = matrix[i, j]
                # Clipped display color based on vmax
                display_val = min(val, vmax)
                color = 'white' if display_val > vmax * 0.55 else 'black'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                        fontsize=9, fontweight='bold', color=color)

        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(MODALITY_NAMES, fontsize=9, rotation=45, ha='right')
        if idx == 0:
            ax.set_yticklabels(MODALITY_NAMES, fontsize=9)
        else:
            ax.set_yticklabels([])

        display = DISPLAY_NAMES.get(method, method)
        off_diag = off_diag_mean(matrix)
        ax.set_title(f'{display}\n(off-diag mean: {off_diag:.3f})',
                     fontsize=10, fontweight='bold', pad=8)

    # Colorbar in dedicated axis
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('Normalized\ncross-correlation', fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Projection orthogonality heatmap")
    parser.add_argument("--checkpoint_dir", type=str, default="outputs/mt10_frac20",
                        help="Directory containing experiment subdirectories")
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    device = 'cpu'  # only extracting weights, no GPU needed
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(__file__), 'figures')
    os.makedirs(output_dir, exist_ok=True)

    scan_root = Path(args.checkpoint_dir)

    matrices = {}
    for method in METHODS_TO_COMPARE:
        ckpt_paths = list(scan_root.rglob(f"{method}_epoch_{args.epoch}.pth"))
        if not ckpt_paths:
            print(f"WARNING: checkpoint not found for {method} in {scan_root}")
            continue

        ckpt = torch.load(str(ckpt_paths[0]), map_location=device, weights_only=False)
        config = ckpt['config']
        model = PrecomputedTokenPolicy(config)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        print(f"Loaded: {method} (epoch {ckpt.get('epoch', '?')})")

        projections = extract_projection_matrices(model, method)
        matrix = compute_weight_orthogonality(projections)
        matrices[method] = matrix

        print(f"  off-diagonal mean: {off_diag_mean(matrix):.4f}")
        print(f"  matrix:\n{matrix}")

        del model

    if len(matrices) >= 2:
        save_path = os.path.join(output_dir, "orthogonality_heatmap.png")
        plot_orthogonality_heatmaps(
            matrices,
            [m for m in METHODS_TO_COMPARE if m in matrices],
            save_path)
    else:
        print("Need at least 2 methods to compare.")


if __name__ == "__main__":
    main()
