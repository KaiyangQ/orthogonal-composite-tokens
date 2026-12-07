"""
Precompute frozen encoder features for all episodes.

Uses:
  - ImageNet-pretrained ResNet-18 (BN→GroupNorm) for corner + gripper images
  - CLIP ViT-B/32 for task name text embeddings

Outputs per episode:
  corner_features.pt   (N, 512)   float32
  gripper_features.pt  (N, 512)   float32

Output global:
  text_embeddings.pt   dict {task_name: (512,)}  float32

Usage:
    python precompute_features.py --benchmark mt10
    python precompute_features.py --benchmark mt50
    python precompute_features.py --benchmark mt10 --batch_size 128
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
from torchvision.io import read_image
import torchvision.transforms as transforms
import clip

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.networks import get_resnet, replace_bn_with_gn
from data.task_names import MT10_TASK_NAMES, MT50_TASK_NAMES

# Default data roots (same as config.py)
DATA_ROOTS = {
    "mt10": os.environ.get("METAWORLD_MT10_ROOT", "./datasets/metaworld10"),
    "mt50": os.environ.get("METAWORLD_MT50_ROOT", "./datasets/metaworld50"),
}

IMAGE_SIZE = 128


def build_backbone(device):
    """Build frozen ImageNet ResNet-18 with GroupNorm."""
    backbone = get_resnet('resnet18', weights='DEFAULT')
    backbone = replace_bn_with_gn(backbone)
    backbone = backbone.to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    print(f"ResNet-18 backbone loaded (ImageNet + GroupNorm), device={device}")
    return backbone


def build_image_transform():
    """Same transform as training: float/255, resize, ImageNet normalize."""
    return transforms.Compose([
        transforms.Lambda(lambda x: x.float() / 255.0),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def extract_episode_features(backbone, image_dir, transform, device,
                              batch_size=64):
    """
    Extract ResNet features for all PNG frames in a directory.
    Returns: (N, 512) float32 tensor on CPU.
    """
    frame_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
    if not frame_files:
        return None

    all_features = []
    for i in range(0, len(frame_files), batch_size):
        batch_files = frame_files[i:i + batch_size]
        imgs = []
        for fname in batch_files:
            img = read_image(os.path.join(image_dir, fname))  # (C, H, W) uint8
            img = transform(img)
            imgs.append(img)
        batch = torch.stack(imgs).to(device)  # (B, C, H, W)

        with torch.no_grad():
            feats = backbone(batch)  # (B, 512)
        all_features.append(feats.cpu())

    return torch.cat(all_features, dim=0)  # (N, 512)


def precompute_text_embeddings(task_names, device):
    """Precompute CLIP text embeddings for all task names."""
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    tokens = clip.tokenize(task_names, truncate=True).to(device)
    with torch.no_grad():
        embeddings = model.encode_text(tokens).float()  # (N_tasks, 512)

    cache = {}
    for name, emb in zip(task_names, embeddings):
        cache[name] = emb.cpu()

    del model
    torch.cuda.empty_cache()
    return cache


def main():
    parser = argparse.ArgumentParser(description="Precompute frozen encoder features")
    parser.add_argument("--benchmark", type=str, default="mt10",
                        choices=["mt10", "mt50"])
    parser.add_argument("--data_root", type=str, default=None,
                        help="Override data root path")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for ResNet inference")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_root = args.data_root or DATA_ROOTS[args.benchmark]
    task_names = MT10_TASK_NAMES if args.benchmark == "mt10" else MT50_TASK_NAMES

    print(f"Benchmark: {args.benchmark}")
    print(f"Data root: {data_root}")
    print(f"Tasks: {len(task_names)}")
    print(f"Device: {device}")

    # --- 1. Precompute text embeddings ---
    print("\n=== Precomputing CLIP text embeddings ===")
    text_cache = precompute_text_embeddings(task_names, device)
    text_path = os.path.join(data_root, "text_embeddings.pt")
    torch.save(text_cache, text_path)
    print(f"Saved text embeddings ({len(text_cache)} tasks) -> {text_path}")

    # --- 2. Precompute vision features ---
    print("\n=== Precomputing ResNet-18 vision features ===")
    backbone = build_backbone(device)
    transform = build_image_transform()

    total_episodes = 0
    total_frames = 0

    for task_name in task_names:
        task_dir = os.path.join(data_root, task_name)
        if not os.path.isdir(task_dir):
            print(f"  SKIP: {task_name} (directory not found)")
            continue

        episode_dirs = sorted([
            d for d in os.listdir(task_dir)
            if os.path.isdir(os.path.join(task_dir, d))
        ])

        for ep_name in tqdm(episode_dirs, desc=task_name, leave=False):
            ep_path = os.path.join(task_dir, ep_name)
            corner_dir = os.path.join(ep_path, "corner")
            gripper_dir = os.path.join(ep_path, "gripperPOV")

            if not (os.path.isdir(corner_dir) and os.path.isdir(gripper_dir)):
                continue

            # Extract corner features
            corner_feats = extract_episode_features(
                backbone, corner_dir, transform, device, args.batch_size)
            if corner_feats is None:
                continue

            # Extract gripper features
            gripper_feats = extract_episode_features(
                backbone, gripper_dir, transform, device, args.batch_size)
            if gripper_feats is None:
                continue

            # Save
            torch.save(corner_feats, os.path.join(ep_path, "corner_features.pt"))
            torch.save(gripper_feats, os.path.join(ep_path, "gripper_features.pt"))

            total_episodes += 1
            total_frames += corner_feats.shape[0] + gripper_feats.shape[0]

        print(f"  {task_name}: {len(episode_dirs)} episodes")

    print(f"\nDone! {total_episodes} episodes, {total_frames} total frames processed.")
    print(f"Text embeddings: {text_path}")
    print(f"Vision features saved as corner_features.pt / gripper_features.pt per episode.")


if __name__ == "__main__":
    main()
