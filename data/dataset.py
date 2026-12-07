"""
Dataset for OCT experiments.
Loads dual-view images, robot state (obs.pkl), and actions.
"""
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torchvision.io import read_image
import numpy as np
import os
import pickle
from typing import List, Tuple, Optional
from tqdm.auto import tqdm

from .task_names import MT10_TASK_NAMES, MT50_TASK_NAMES


class OCTDataset(Dataset):
    """
    Dataset for four-modality composite token experiments.

    Returns per sample:
        image_seq_view1: (history_horizon, C, H, W)  corner images
        image_seq_view2: (history_horizon, C, H, W)  gripper images
        state_seq:       (history_horizon, state_dim) robot proprioception
        action_seq:      (action_horizon, action_dim) target actions
        task_description: str                          task name
    """

    def __init__(self, task_names: List[str], config: dict,
                 transform: Optional[transforms.Compose] = None):
        self.task_names = task_names
        self.config = config
        self.transform = transform
        self.data_root = config['data_root']
        self.view1_dir = config['view1_dir_name']
        self.view2_dir = config['view2_dir_name']

        self.trajectories_meta = self._scan_data()
        self.sample_index_map = self._build_index_map()
        self.num_samples = len(self.sample_index_map)

        print(f"OCTDataset initialized: {len(self.trajectories_meta)} trajectories, "
              f"{self.num_samples} valid samples")
        if self.num_samples == 0:
            print("WARNING: No valid samples found. Check data_root and task names.")

    # ------------------------------------------------------------------
    def _get_min_seq_len(self) -> int:
        return self.config['history_horizon'] + self.config['action_horizon'] - 1

    def _scan_data(self) -> List[dict]:
        trajectories = []
        for task_id, task_name in enumerate(tqdm(self.task_names, desc="Scanning tasks")):
            task_dir = os.path.join(self.data_root, task_name)
            if not os.path.isdir(task_dir):
                continue

            episode_dirs = sorted([
                os.path.join(task_dir, d) for d in os.listdir(task_dir)
                if os.path.isdir(os.path.join(task_dir, d))
            ])

            for ep_path in episode_dirs:
                actions_file = os.path.join(ep_path, "actions.pkl")
                obs_file = os.path.join(ep_path, "obs.pkl")
                v1_dir = os.path.join(ep_path, self.view1_dir)
                v2_dir = os.path.join(ep_path, self.view2_dir)

                if not (os.path.isdir(v1_dir) and os.path.isdir(v2_dir)):
                    continue
                if not os.path.isfile(actions_file):
                    continue

                try:
                    with open(actions_file, "rb") as f:
                        actions = np.array(pickle.load(f), dtype=np.float32)
                except Exception as e:
                    print(f"  Warning: cannot load {actions_file}: {e}")
                    continue

                # Load obs.pkl (robot state)
                obs = None
                if os.path.isfile(obs_file):
                    try:
                        with open(obs_file, "rb") as f:
                            obs = np.array(pickle.load(f), dtype=np.float32)
                    except Exception as e:
                        print(f"  Warning: cannot load {obs_file}: {e}")

                # Determine effective episode length from frames available
                num_frames_v1 = len([f for f in os.listdir(v1_dir) if f.endswith('.png')])
                num_frames_v2 = len([f for f in os.listdir(v2_dir) if f.endswith('.png')])
                ep_len = min(actions.shape[0], num_frames_v1, num_frames_v2)
                if obs is not None:
                    ep_len = min(ep_len, obs.shape[0])

                if ep_len < self._get_min_seq_len():
                    continue

                # Truncate arrays to effective length
                actions = actions[:ep_len]
                if obs is not None:
                    obs = obs[:ep_len]

                trajectories.append({
                    "task_id": task_id,
                    "task_name": task_name,
                    "episode_path": ep_path,
                    "actions": actions,
                    "obs": obs,      # may be None if obs.pkl missing
                    "length": ep_len,
                })

        return trajectories

    def _build_index_map(self) -> List[Tuple[int, int]]:
        index_map = []
        hist_h = self.config['history_horizon']
        act_h = self.config['action_horizon']
        for traj_idx, meta in enumerate(self.trajectories_meta):
            traj_len = meta['length']
            min_t = hist_h - 1
            max_t = traj_len - act_h
            for t in range(min_t, max_t + 1):
                index_map.append((traj_idx, t))
        return index_map

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        traj_idx, t = self.sample_index_map[idx]
        meta = self.trajectories_meta[traj_idx]
        ep_path = meta['episode_path']
        hist_h = self.config['history_horizon']
        act_h = self.config['action_horizon']
        state_dim = self.config['state_dim']

        start_img = t - hist_h + 1
        end_img = t + 1  # exclusive

        # --- Load images ---
        imgs_v1, imgs_v2 = [], []
        v1_dir = os.path.join(ep_path, self.view1_dir)
        v2_dir = os.path.join(ep_path, self.view2_dir)
        for i in range(start_img, end_img):
            fname = f"frame_{i:04d}.png"
            img1 = read_image(os.path.join(v1_dir, fname))
            img2 = read_image(os.path.join(v2_dir, fname))
            if self.transform:
                img1 = self.transform(img1)
                img2 = self.transform(img2)
            imgs_v1.append(img1)
            imgs_v2.append(img2)

        image_seq_v1 = torch.stack(imgs_v1)   # (T, C, H, W)
        image_seq_v2 = torch.stack(imgs_v2)   # (T, C, H, W)

        # --- Load state ---
        if meta['obs'] is not None:
            state_seq = meta['obs'][start_img:end_img]  # (T, obs_dim)
            # Truncate or pad to state_dim
            if state_seq.shape[1] > state_dim:
                state_seq = state_seq[:, :state_dim]
            elif state_seq.shape[1] < state_dim:
                pad = np.zeros((state_seq.shape[0], state_dim - state_seq.shape[1]),
                               dtype=np.float32)
                state_seq = np.concatenate([state_seq, pad], axis=1)
            state_seq = torch.from_numpy(state_seq)
        else:
            state_seq = torch.zeros(hist_h, state_dim)

        # --- Load actions ---
        action_seq = torch.from_numpy(
            meta['actions'][t:t + act_h].copy()
        )  # (act_h, action_dim)

        task_description = meta['task_name']

        return image_seq_v1, image_seq_v2, state_seq, action_seq, task_description


# ---------- helpers ----------

class _ToFloatDiv255:
    """Picklable replacement for lambda x: x.float() / 255.0 (Windows multiprocessing)."""
    def __call__(self, x):
        return x.float() / 255.0


def get_default_transforms(config: dict) -> transforms.Compose:
    return transforms.Compose([
        _ToFloatDiv255(),
        transforms.Resize((config['image_size'], config['image_size']), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


class PrecomputedDataset(Dataset):
    """
    Dataset loading precomputed frozen encoder features.

    Expects per episode:
      corner_features.pt   (N, 512)
      gripper_features.pt  (N, 512)
      obs.pkl              (N, 39)
      actions.pkl          (N, 4)

    And a global text embedding cache:
      {data_root}/text_embeddings.pt  dict {task_name: (512,)}

    Returns per sample:
        vis1_feat:    (history_horizon, 512)
        vis2_feat:    (history_horizon, 512)
        state_seq:    (history_horizon, state_dim)
        action_seq:   (action_horizon, action_dim)
        text_feat:    (512,)
    """

    def __init__(self, task_names: List[str], config: dict):
        self.task_names = task_names
        self.config = config
        self.data_root = config['data_root']
        self.data_fraction = config.get('data_fraction', 1.0)

        # Load text embedding cache
        text_path = os.path.join(self.data_root, "text_embeddings.pt")
        self.text_cache = torch.load(text_path, map_location='cpu', weights_only=True)
        print(f"Loaded text embeddings: {len(self.text_cache)} tasks from {text_path}")

        self.trajectories_meta = self._scan_data()

        # Subsample episodes if data_fraction < 1.0
        if self.data_fraction < 1.0:
            self.trajectories_meta = self._subsample_episodes(self.data_fraction)

        self.sample_index_map = self._build_index_map()
        self.num_samples = len(self.sample_index_map)

        frac_str = f" (data_fraction={self.data_fraction})" if self.data_fraction < 1.0 else ""
        print(f"PrecomputedDataset: {len(self.trajectories_meta)} trajectories, "
              f"{self.num_samples} valid samples{frac_str}")
        if self.num_samples == 0:
            print("WARNING: No valid samples found. Did you run precompute_features.py?")

    def _get_min_seq_len(self) -> int:
        return self.config['history_horizon'] + self.config['action_horizon'] - 1

    def _subsample_episodes(self, fraction: float) -> List[dict]:
        """
        Subsample episodes per task to simulate limited data.
        Uses fixed seed (42) so all methods see the exact same subset.
        """
        import random as _rng
        rng = _rng.Random(42)  # independent RNG, won't affect training seed

        # Group by task
        from collections import defaultdict
        by_task = defaultdict(list)
        for meta in self.trajectories_meta:
            by_task[meta['task_name']].append(meta)

        subsampled = []
        for task_name in sorted(by_task.keys()):
            episodes = by_task[task_name]
            k = max(1, int(len(episodes) * fraction))  # at least 1 episode
            chosen = rng.sample(episodes, k)
            subsampled.extend(chosen)

        total_orig = len(self.trajectories_meta)
        print(f"  Subsampled: {total_orig} -> {len(subsampled)} episodes "
              f"({fraction*100:.0f}%)")
        return subsampled

    def _scan_data(self) -> List[dict]:
        trajectories = []
        for task_id, task_name in enumerate(tqdm(self.task_names, desc="Scanning tasks")):
            task_dir = os.path.join(self.data_root, task_name)
            if not os.path.isdir(task_dir):
                continue

            episode_dirs = sorted([
                os.path.join(task_dir, d) for d in os.listdir(task_dir)
                if os.path.isdir(os.path.join(task_dir, d))
            ])

            for ep_path in episode_dirs:
                actions_file = os.path.join(ep_path, "actions.pkl")
                obs_file = os.path.join(ep_path, "obs.pkl")
                corner_feat_file = os.path.join(ep_path, "corner_features.pt")
                gripper_feat_file = os.path.join(ep_path, "gripper_features.pt")

                # Require precomputed features
                if not (os.path.isfile(corner_feat_file) and
                        os.path.isfile(gripper_feat_file)):
                    continue
                if not os.path.isfile(actions_file):
                    continue

                try:
                    with open(actions_file, "rb") as f:
                        actions = np.array(pickle.load(f), dtype=np.float32)
                except Exception as e:
                    print(f"  Warning: cannot load {actions_file}: {e}")
                    continue

                # Load precomputed features
                corner_feats = torch.load(corner_feat_file, map_location='cpu',
                                          weights_only=True)
                gripper_feats = torch.load(gripper_feat_file, map_location='cpu',
                                           weights_only=True)

                # Load obs
                obs = None
                if os.path.isfile(obs_file):
                    try:
                        with open(obs_file, "rb") as f:
                            obs = np.array(pickle.load(f), dtype=np.float32)
                    except Exception:
                        pass

                # Effective length
                ep_len = min(actions.shape[0], corner_feats.shape[0],
                             gripper_feats.shape[0])
                if obs is not None:
                    ep_len = min(ep_len, obs.shape[0])

                if ep_len < self._get_min_seq_len():
                    continue

                actions = actions[:ep_len]
                corner_feats = corner_feats[:ep_len]
                gripper_feats = gripper_feats[:ep_len]
                if obs is not None:
                    obs = obs[:ep_len]

                trajectories.append({
                    "task_id": task_id,
                    "task_name": task_name,
                    "episode_path": ep_path,
                    "actions": actions,
                    "obs": obs,
                    "corner_feats": corner_feats,    # (N, 512)
                    "gripper_feats": gripper_feats,  # (N, 512)
                    "length": ep_len,
                })

        return trajectories

    def _build_index_map(self) -> List[Tuple[int, int]]:
        index_map = []
        hist_h = self.config['history_horizon']
        act_h = self.config['action_horizon']
        for traj_idx, meta in enumerate(self.trajectories_meta):
            traj_len = meta['length']
            min_t = hist_h - 1
            max_t = traj_len - act_h
            for t in range(min_t, max_t + 1):
                index_map.append((traj_idx, t))
        return index_map

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        traj_idx, t = self.sample_index_map[idx]
        meta = self.trajectories_meta[traj_idx]
        hist_h = self.config['history_horizon']
        act_h = self.config['action_horizon']
        state_dim = self.config['state_dim']

        start = t - hist_h + 1
        end = t + 1

        # Precomputed vision features
        vis1_feat = meta['corner_feats'][start:end]     # (T, 512)
        vis2_feat = meta['gripper_feats'][start:end]    # (T, 512)

        # State
        if meta['obs'] is not None:
            state_seq = meta['obs'][start:end]
            if state_seq.shape[1] > state_dim:
                state_seq = state_seq[:, :state_dim]
            elif state_seq.shape[1] < state_dim:
                pad = np.zeros((state_seq.shape[0], state_dim - state_seq.shape[1]),
                               dtype=np.float32)
                state_seq = np.concatenate([state_seq, pad], axis=1)
            state_seq = torch.from_numpy(state_seq)
        else:
            state_seq = torch.zeros(hist_h, state_dim)

        # Actions
        action_seq = torch.from_numpy(meta['actions'][t:t + act_h].copy())

        # Text embedding (precomputed)
        text_feat = self.text_cache[meta['task_name']]  # (512,)

        return vis1_feat, vis2_feat, state_seq, action_seq, text_feat


def get_precomputed_dataloader(config: dict):
    """Create dataloader for precomputed features."""
    task_names = config['task_names']
    dataset = PrecomputedDataset(task_names, config)
    if len(dataset) == 0:
        raise ValueError("PrecomputedDataset is empty. Run precompute_features.py first.")

    num_workers = config.get('num_workers', 8)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    return dataloader


def get_dataloader(config: dict, transform=None):
    from . import custom_collate_fn

    task_names = config['task_names']
    dataset = OCTDataset(task_names, config, transform=transform)
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Check data_root and task_names.")

    num_workers = config.get('num_workers', 8)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        collate_fn=custom_collate_fn,
    )
    return dataloader
