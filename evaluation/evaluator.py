"""
Evaluator for OCT Composite Token policies on MetaWorld.

Supports both:
  - PrecomputedTokenPolicy checkpoints (precomputed=True in metadata):
    Loads frozen ResNet-18 + CLIP at eval time to encode live images/text.
  - Legacy CompositeTokenPolicy checkpoints (precomputed=False or missing):
    Loads the full model with ResNet + CLIP inside.

Usage:
    # Evaluate a single checkpoint:
    python -m evaluation.evaluator \
        --checkpoint outputs/mt10/orthogonal_hard/checkpoints/orthogonal_hard_epoch_200.pth

    # Evaluate all checkpoints in an output directory:
    python -m evaluation.evaluator --scan_dir outputs/mt10 --epoch 200

    # Evaluate specific tasks only:
    python -m evaluation.evaluator --checkpoint ... --tasks 0-9
"""
import torch
import numpy as np
import os
import json
import random
import argparse
import sys
import cv2
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from PIL import Image
from collections import deque

import torchvision.transforms as transforms
import clip

sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CompositeTokenPolicy, PrecomputedTokenPolicy
from models.networks import get_resnet, replace_bn_with_gn
from data.task_names import (
    MT10_TASK_NAMES,
    MT50_TASK_NAMES,
)
from utils import get_experiment_name


class VideoRecorder:
    """Records evaluation episodes as MP4 videos using cv2.VideoWriter."""

    def __init__(self, save_dir, fps=30):
        self.save_dir = Path(save_dir)
        self.fps = fps
        self._writers = {}       # view_name -> cv2.VideoWriter
        self._video_paths = {}   # view_name -> Path

    def start_episode(self, task_name, episode_idx, frame_size, views=('corner', 'gripper')):
        """Start recording an episode.

        Args:
            task_name: MetaWorld task name (used as subdirectory).
            episode_idx: episode number.
            frame_size: (width, height) of frames.
            views: tuple of view names to record.
        """
        self.stop()  # safety: release any previous writers
        task_dir = self.save_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        for view in views:
            video_name = f"{task_name}_ep{episode_idx:03d}_{view}_PENDING_{timestamp}.mp4"
            video_path = task_dir / video_name
            writer = cv2.VideoWriter(str(video_path), fourcc, self.fps, frame_size)
            self._writers[view] = writer
            self._video_paths[view] = video_path

    def add_frame(self, view_name, frame):
        """Add an RGB uint8 numpy frame for a specific view.

        Args:
            view_name: 'corner' or 'gripper'.
            frame: numpy array (H, W, 3), RGB, uint8.
        """
        writer = self._writers.get(view_name)
        if writer is None:
            return
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(bgr)

    def end_episode(self, success):
        """Finalize videos, rename with SUCCESS/FAILURE status.

        Returns:
            dict of view_name -> final video Path.
        """
        result_paths = {}
        for view, writer in self._writers.items():
            writer.release()
            video_path = self._video_paths.get(view)
            if video_path is not None and video_path.exists():
                status = "SUCCESS" if success else "FAILURE"
                new_name = video_path.name.replace("PENDING", status)
                new_path = video_path.parent / new_name
                os.rename(video_path, new_path)
                result_paths[view] = new_path
        self._writers.clear()
        self._video_paths.clear()
        return result_paths

    def stop(self):
        """Release any open writers without renaming."""
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()
        self._video_paths.clear()


def resolve_task_list(train_config):
    """Resolve evaluation tasks from the saved training config.

    Prefer the explicit task list stored in the checkpoint config so eval stays
    aligned with the exact training benchmark, including custom subsets.
    Fall back to benchmark-name mapping for older checkpoints.
    """
    task_names = train_config.get('task_names')
    if task_names:
        return task_names

    benchmark = train_config.get('benchmark', 'mt10')
    benchmark_base = benchmark.split('_frac')[0]

    benchmark_to_tasks = {
        'mt10': MT10_TASK_NAMES,
        'mt50': MT50_TASK_NAMES,
    }
    return benchmark_to_tasks.get(benchmark_base, MT10_TASK_NAMES)


class FrozenEncoderWrapper:
    """
    Wraps a PrecomputedTokenPolicy with frozen ResNet-18 + CLIP
    for live MetaWorld evaluation.

    Supports modality dropout via `drop_modality` attribute:
        'vis1'  — zero out corner camera features
        'vis2'  — zero out gripper camera features
        'state' — zero out proprioceptive state
        'text'  — zero out CLIP text embedding
        None    — no dropout (default)

    Supports noise injection via `noise_modality` + `noise_alpha`:
        noise_modality: list of modalities to corrupt, e.g. ['vis1'] or ['vis1', 'state']
        noise_alpha: float, noise ratio (0.0 = no noise)
        Formula: noisy_feat = feat + alpha * ||feat|| * N(0, I)
    """

    VALID_DROP_MODALITIES = (None, 'vis1', 'vis2', 'state', 'text')
    VALID_NOISE_MODALITIES = ('vis1', 'vis2', 'state')

    def __init__(self, policy: PrecomputedTokenPolicy, device: str,
                 drop_modality: str = None,
                 noise_modality=None, noise_alpha: float = 0.0):
        self.policy = policy
        self.device = device
        self.drop_modality = drop_modality
        # Normalize noise_modality to a list
        if noise_modality is None:
            self.noise_modalities = []
        elif isinstance(noise_modality, str):
            self.noise_modalities = [noise_modality]
        else:
            self.noise_modalities = list(noise_modality)
        self.noise_alpha = noise_alpha

        if drop_modality not in self.VALID_DROP_MODALITIES:
            raise ValueError(
                f"drop_modality must be one of {self.VALID_DROP_MODALITIES}, "
                f"got '{drop_modality}'")
        for nm in self.noise_modalities:
            if nm not in self.VALID_NOISE_MODALITIES:
                raise ValueError(
                    f"noise_modality must be one of {self.VALID_NOISE_MODALITIES}, "
                    f"got '{nm}'")

        # Frozen ResNet-18 (same as precompute_features.py)
        self.backbone = get_resnet('resnet18', weights='DEFAULT')
        self.backbone = replace_bn_with_gn(self.backbone)
        self.backbone = self.backbone.to(device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Frozen CLIP
        self.clip_model, _ = clip.load("ViT-B/32", device=device)
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad = False

        # Text embedding cache (computed on first use)
        self._text_cache = {}

    def encode_images(self, img_seq: torch.Tensor) -> torch.Tensor:
        """
        Encode a sequence of images through frozen ResNet.
        Args: img_seq (1, T, C, H, W)
        Returns: (1, T, 512)
        """
        B, T, C, H, W = img_seq.shape
        flat = img_seq.reshape(B * T, C, H, W)
        with torch.no_grad():
            feats = self.backbone(flat)  # (B*T, 512)
        return feats.reshape(B, T, -1)

    def encode_text(self, task_name: str) -> torch.Tensor:
        """Encode task name through frozen CLIP. Returns (1, 512)."""
        if task_name not in self._text_cache:
            tokens = clip.tokenize([task_name], truncate=True).to(self.device)
            with torch.no_grad():
                emb = self.clip_model.encode_text(tokens).float()  # (1, 512)
            self._text_cache[task_name] = emb
        return self._text_cache[task_name]

    def predict_action(self, v1_seq, v2_seq, state_seq, task_name):
        """
        Full prediction: images → ResNet → features → policy → actions.
        Args:
            v1_seq: (1, T, C, H, W) corner images
            v2_seq: (1, T, C, H, W) gripper images
            state_seq: (1, T, state_dim)
            task_name: str
        Returns: (1, action_horizon, action_dim)
        """
        vis1_feat = self.encode_images(v1_seq)      # (1, T, 512)
        vis2_feat = self.encode_images(v2_seq)      # (1, T, 512)
        text_feat = self.encode_text(task_name)      # (1, 512)

        # Modality dropout: zero out the dropped modality's features
        if self.drop_modality == 'vis1':
            vis1_feat = torch.zeros_like(vis1_feat)
        elif self.drop_modality == 'vis2':
            vis2_feat = torch.zeros_like(vis2_feat)
        elif self.drop_modality == 'state':
            state_seq = torch.zeros_like(state_seq)
        elif self.drop_modality == 'text':
            text_feat = torch.zeros_like(text_feat)

        # Noise injection: feat = feat + alpha * ||feat|| * N(0, I)
        if self.noise_modalities and self.noise_alpha > 0:
            for nm in self.noise_modalities:
                if nm == 'vis1':
                    norm = vis1_feat.norm(dim=-1, keepdim=True)  # (1, T, 1)
                    vis1_feat = vis1_feat + self.noise_alpha * norm * torch.randn_like(vis1_feat)
                elif nm == 'vis2':
                    norm = vis2_feat.norm(dim=-1, keepdim=True)
                    vis2_feat = vis2_feat + self.noise_alpha * norm * torch.randn_like(vis2_feat)
                elif nm == 'state':
                    norm = state_seq.norm(dim=-1, keepdim=True)
                    state_seq = state_seq + self.noise_alpha * norm * torch.randn_like(state_seq)

        return self.policy.predict_action(vis1_feat, vis2_feat, state_seq, text_feat)


class OCTEvaluator:
    """Evaluate a trained policy on MetaWorld tasks."""

    def __init__(self, eval_config: dict = None):
        self.eval_config = eval_config or self._default_eval_config()
        self.device = self.eval_config['device']
        self._setup_seeds()

    @staticmethod
    def _default_eval_config():
        return {
            "num_eval_episodes": 50,
            "max_episode_steps": 200,
            "seed": 101,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "env_view1_camera": "corner",
            "env_view2_camera": "gripperPOV",
            "peg_insert_side_v2_view1_camera": "corner2",
        }

    def _setup_seeds(self):
        seed = self.eval_config['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    def load_model(self, checkpoint_path: str, drop_modality: str = None,
                   noise_modality=None, noise_alpha: float = 0.0):
        """
        Load model from checkpoint.
        Args:
            checkpoint_path: path to .pth file
            drop_modality: modality to zero out during eval (vis1/vis2/state/text/None)
            noise_modality: str or list of str, modality(ies) to add noise to
            noise_alpha: noise ratio (0.0 = no noise)
        Returns (model_or_wrapper, train_config, is_precomputed).
        """
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found: {checkpoint_path}")
            return None, None, False

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        train_config = ckpt['config']
        is_precomputed = ckpt.get('precomputed', False)

        exp_name = ckpt.get('experiment_name', 'unknown')
        epoch = ckpt.get('epoch', '?')
        token_type = ckpt.get('token_type', train_config.get('token_type', '?'))
        ortho_method = ckpt.get('ortho_method', train_config.get('ortho_method', '?'))

        # Normalize noise_modality for logging
        if noise_modality is None:
            nm_list = []
        elif isinstance(noise_modality, str):
            nm_list = [noise_modality]
        else:
            nm_list = list(noise_modality)

        extra_str = ""
        if drop_modality:
            extra_str += f", drop={drop_modality}"
        if nm_list and noise_alpha > 0:
            extra_str += f", noise={'+'.join(nm_list)}(α={noise_alpha})"

        if is_precomputed:
            policy = PrecomputedTokenPolicy(train_config).to(self.device)
            policy.load_state_dict(ckpt['model_state_dict'])
            policy.eval()
            wrapper = FrozenEncoderWrapper(policy, self.device,
                                           drop_modality=drop_modality,
                                           noise_modality=noise_modality,
                                           noise_alpha=noise_alpha)
            print(f"Loaded (precomputed): {exp_name} (epoch {epoch}) | "
                  f"token={token_type}, ortho={ortho_method}{extra_str}")
            return wrapper, train_config, True
        else:
            model = CompositeTokenPolicy(train_config).to(self.device)
            model.load_state_dict(ckpt['model_state_dict'])
            model.eval()
            if drop_modality or noise_modality:
                print(f"WARNING: drop/noise not supported for legacy models (ignored)")
            print(f"Loaded (legacy): {exp_name} (epoch {epoch}) | "
                  f"token={token_type}, ortho={ortho_method}")
            return model, train_config, False

    # ------------------------------------------------------------------
    # Environment helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_env_name(task_name):
        """Map v2 task names to v3 for MetaWorld 3.x compatibility."""
        if task_name.endswith('-v2'):
            return task_name[:-1] + '3'
        return task_name

    def _make_envs(self, task_name):
        import metaworld
        from metaworld import MT1

        env_name = self._to_env_name(task_name)
        mt1 = MT1(env_name)
        env_cls = mt1.train_classes[env_name]

        view1_cam = self.eval_config['env_view1_camera']
        if task_name in ('peg-insert-side-v2', 'peg-insert-side-v3'):
            view1_cam = self.eval_config['peg_insert_side_v2_view1_camera']
        view2_cam = self.eval_config['env_view2_camera']

        env1 = env_cls(render_mode='rgb_array', camera_name=view1_cam)
        env2 = env_cls(render_mode='rgb_array', camera_name=view2_cam)

        available_tasks = [t for t in mt1.train_tasks if t.env_name == env_name]
        if not available_tasks:
            available_tasks = mt1.train_tasks
        return env1, env2, available_tasks

    def _get_obs_frames(self, env1, env2, transform, return_raw=False):
        """Render both cameras, return (img1_tensor, img2_tensor).

        If return_raw=True, returns (t1, t2, raw1, raw2) where raw1/raw2
        are flipped numpy arrays (H, W, 3) suitable for video recording.
        """
        frame1 = env1.render()
        frame2 = env2.render()
        if not isinstance(frame1, np.ndarray):
            frame1 = np.array(frame1)
        if not isinstance(frame2, np.ndarray):
            frame2 = np.array(frame2)

        img1 = Image.fromarray(frame1).transpose(Image.FLIP_TOP_BOTTOM)
        img2 = Image.fromarray(frame2).transpose(Image.FLIP_TOP_BOTTOM)

        t1 = transform(img1).to(self.device)
        t2 = transform(img2).to(self.device)

        if return_raw:
            return t1, t2, np.array(img1), np.array(img2)
        return t1, t2

    # ------------------------------------------------------------------
    # Evaluate one task
    # ------------------------------------------------------------------
    def evaluate_task(self, model_or_wrapper, train_config, task_name,
                      is_precomputed=False, video_recorder=None):
        """
        Evaluate on a single MetaWorld task.
        model_or_wrapper: FrozenEncoderWrapper (precomputed) or CompositeTokenPolicy (legacy)
        video_recorder: optional VideoRecorder instance for recording episodes.
        """
        image_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(
                (train_config['image_size'], train_config['image_size']),
                antialias=True),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        recording = video_recorder is not None

        try:
            env1, env2, available_tasks = self._make_envs(task_name)
        except Exception as e:
            print(f"  Cannot create env for {task_name}: {e}")
            return {task_name: {"success_rate": 0.0, "average_reward": 0.0,
                                "average_length": 0.0, "episodes_run": 0}}

        hist_h = train_config['history_horizon']
        state_dim = train_config['state_dim']
        num_episodes = self.eval_config['num_eval_episodes']
        max_steps = self.eval_config['max_episode_steps']

        # Determine which views to record
        video_views = self.eval_config.get('video_views', ('corner', 'gripper'))

        num_success = 0
        total_reward = 0.0
        ep_lengths = []

        for i_ep, task_var in enumerate(tqdm(available_tasks, desc=task_name)):
            if i_ep >= num_episodes:
                break

            try:
                env1.set_task(task_var)
                env2.set_task(task_var)
                obs1, _ = env1.reset()
                _ = env2.reset()
            except Exception:
                ep_lengths.append(0)
                continue

            v1_history = deque(maxlen=hist_h)
            v2_history = deque(maxlen=hist_h)
            state_history = deque(maxlen=hist_h)
            action_buffer = deque()

            if recording:
                obs_result = self._get_obs_frames(
                    env1, env2, image_transform, return_raw=True)
                t1, t2, raw1, raw2 = obs_result
                # Determine frame size from first render (width, height)
                frame_size = (raw1.shape[1], raw1.shape[0])
                video_recorder.start_episode(
                    task_name, i_ep, frame_size, views=video_views)
                if 'corner' in video_views:
                    video_recorder.add_frame('corner', raw1)
                if 'gripper' in video_views:
                    video_recorder.add_frame('gripper', raw2)
            else:
                t1, t2 = self._get_obs_frames(env1, env2, image_transform)

            raw_state = torch.from_numpy(
                np.array(obs1[:state_dim], dtype=np.float32)
            ).to(self.device)

            for _ in range(hist_h):
                v1_history.append(t1.clone())
                v2_history.append(t2.clone())
                state_history.append(raw_state.clone())

            ep_reward = 0.0
            ep_success = False

            for step in range(max_steps):
                v1_seq = torch.stack(list(v1_history)).unsqueeze(0)
                v2_seq = torch.stack(list(v2_history)).unsqueeze(0)
                st_seq = torch.stack(list(state_history)).unsqueeze(0)

                if not action_buffer:
                    if is_precomputed:
                        pred = model_or_wrapper.predict_action(
                            v1_seq, v2_seq, st_seq, task_name)
                    else:
                        pred = model_or_wrapper.predict_action(
                            v1_seq, v2_seq, st_seq, [task_name])
                    action_buffer.extend(pred[0].cpu().numpy())

                action = action_buffer.popleft()

                try:
                    obs1, reward, terminate, truncate, info = env1.step(action)
                    _ = env2.step(action)
                    done = terminate or truncate
                    ep_success = info.get('success', 0.0) > 0.0
                    ep_reward += reward
                except Exception:
                    break

                if recording:
                    obs_result = self._get_obs_frames(
                        env1, env2, image_transform, return_raw=True)
                    t1, t2, raw1, raw2 = obs_result
                    if 'corner' in video_views:
                        video_recorder.add_frame('corner', raw1)
                    if 'gripper' in video_views:
                        video_recorder.add_frame('gripper', raw2)
                else:
                    t1, t2 = self._get_obs_frames(env1, env2, image_transform)

                raw_state = torch.from_numpy(
                    np.array(obs1[:state_dim], dtype=np.float32)
                ).to(self.device)
                v1_history.append(t1)
                v2_history.append(t2)
                state_history.append(raw_state)

                if ep_success or done:
                    break

            if recording:
                paths = video_recorder.end_episode(ep_success)
                if paths:
                    status = "SUCCESS" if ep_success else "FAILURE"
                    for view, p in paths.items():
                        print(f"    Video [{status}]: {p}")

            if ep_success:
                num_success += 1
            total_reward += ep_reward
            ep_lengths.append(step + 1)

        episodes_run = min(len(available_tasks), num_episodes)
        sr = (num_success / episodes_run * 100) if episodes_run else 0.0
        ar = total_reward / episodes_run if episodes_run else 0.0
        al = float(np.mean(ep_lengths)) if ep_lengths else 0.0

        try:
            env1.close()
            env2.close()
        except Exception:
            pass

        result = {
            task_name: {
                "success_rate": sr,
                "average_reward": ar,
                "average_length": al,
                "episodes_run": episodes_run,
                "successful_episodes": num_success,
            }
        }
        print(f"  {task_name}: SR={sr:.1f}% ({num_success}/{episodes_run}), "
              f"AvgR={ar:.2f}, AvgLen={al:.1f}")
        return result

    # ------------------------------------------------------------------
    # Evaluate multiple tasks
    # ------------------------------------------------------------------
    def evaluate_checkpoint(self, checkpoint_path: str, task_indices=None,
                            drop_modality: str = None,
                            noise_modality=None, noise_alpha: float = 0.0,
                            video_recorder=None):
        """
        Evaluate a checkpoint on specified tasks (default: all tasks for the benchmark).
        Saves results as JSON beside the checkpoint.

        Args:
            drop_modality: modality to zero out (vis1/vis2/state/text/None).
            noise_modality: str or list of str, modality(ies) to add noise to.
            noise_alpha: noise ratio (0.0 = no noise).
            video_recorder: optional VideoRecorder for recording episodes.
        """
        model_or_wrapper, train_config, is_precomputed = self.load_model(
            checkpoint_path, drop_modality=drop_modality,
            noise_modality=noise_modality, noise_alpha=noise_alpha)
        if model_or_wrapper is None:
            return None

        # Normalize noise_modality to sorted list for consistent naming
        if noise_modality is None:
            noise_list = []
        elif isinstance(noise_modality, str):
            noise_list = [noise_modality]
        else:
            noise_list = sorted(noise_modality)

        benchmark = train_config.get('benchmark', 'mt10')
        task_list = resolve_task_list(train_config)

        if task_indices is not None:
            task_list = [task_list[i] for i in task_indices
                         if 0 <= i < len(task_list)]

        exp_name = get_experiment_name(train_config)
        extra_str = ""
        if drop_modality:
            extra_str += f" [DROP {drop_modality}]"
        if noise_list and noise_alpha > 0:
            extra_str += f" [NOISE {'+'.join(noise_list)} α={noise_alpha}]"
        print(f"\nEvaluating {exp_name} on {len(task_list)} tasks ({benchmark})"
              f" [{'precomputed' if is_precomputed else 'legacy'}]{extra_str}")

        all_results = {}
        for task_name in task_list:
            result = self.evaluate_task(model_or_wrapper, train_config,
                                        task_name, is_precomputed,
                                        video_recorder=video_recorder)
            all_results.update(result)

        # Aggregate
        task_results = list(all_results.values())
        avg_sr = np.mean([r['success_rate'] for r in task_results])
        avg_rw = np.mean([r['average_reward'] for r in task_results])
        all_results['_aggregate'] = {
            'avg_success_rate': float(avg_sr),
            'avg_reward': float(avg_rw),
            'total_tasks': len(task_results),
            'successful_tasks': sum(1 for r in task_results if r['success_rate'] > 0),
            'experiment_name': exp_name,
            'benchmark': benchmark,
            'precomputed': is_precomputed,
            'drop_modality': drop_modality,
            'noise_modality': noise_list if noise_list else None,
            'noise_alpha': noise_alpha,
        }

        print(f"\nAggregate: SR={avg_sr:.1f}%, AvgR={avg_rw:.2f}")

        # Save results
        ckpt_dir = os.path.dirname(checkpoint_path)
        ckpt_stem = os.path.basename(checkpoint_path).replace('.pth', '')
        eval_seed = self.eval_config.get('seed', 101)
        suffix = ""
        if drop_modality:
            suffix += f"_drop_{drop_modality}"
        if noise_list and noise_alpha > 0:
            # Use enough decimal places to distinguish small alphas (0.01 vs 0.1)
            alpha_str = f"{noise_alpha:g}".replace('.', 'p')
            noise_tag = "+".join(sorted(noise_list))
            suffix += f"_noise_{noise_tag}_a{alpha_str}"
        if eval_seed != 101:
            suffix += f"_seed{eval_seed}"
        result_path = os.path.join(ckpt_dir, f"eval_{ckpt_stem}{suffix}.json")
        with open(result_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=lambda o: float(o) if hasattr(o, 'item') else str(o))
        print(f"Results saved to {result_path}")

        return all_results


# ---------------------------------------------------------------
# CLI
# ---------------------------------------------------------------
def parse_task_range(s):
    if s.lower() == 'all':
        return None
    indices = []
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            a, b = map(int, part.split('-'))
            indices.extend(range(a, b + 1))
        else:
            indices.append(int(part))
    return sorted(set(indices))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate OCT checkpoints on MetaWorld"
    )
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a single checkpoint.")
    parser.add_argument("--scan_dir", type=str, default=None,
                        help="Scan directory for checkpoints to evaluate.")
    parser.add_argument("--epoch", type=int, default=200,
                        help="Which epoch to look for when scanning (default: 200).")
    parser.add_argument("--tasks", type=str, default="all",
                        help="Task range: 'all', '0-9', '0,3,5'.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--drop_modality", type=str, default=None,
                        choices=['vis1', 'vis2', 'state', 'text', 'all'],
                        help="Modality robustness test: zero out a modality's features "
                             "during evaluation. 'all' runs 4 separate evaluations "
                             "(one per modality). Only works with precomputed checkpoints.")
    parser.add_argument("--noise_modality", type=str, default=None,
                        help="Noise robustness test: add Gaussian noise to modality(ies). "
                             "Comma-separated for multi-modality noise, e.g. 'vis1,state'. "
                             "Valid: vis1, vis2, state. Use with --noise_alpha.")
    parser.add_argument("--noise_alpha", type=str, default=None,
                        help="Noise ratio(s), comma-separated. "
                             "E.g. '0.1,0.3,0.5,1.0'. Each value runs a separate eval. "
                             "Formula: noisy = feat + alpha * ||feat|| * N(0,I)")
    # Video recording
    parser.add_argument("--record_video", action="store_true",
                        help="Record evaluation episodes as MP4 videos.")
    parser.add_argument("--video_dir", type=str, default="./videos",
                        help="Directory to save recorded videos (default: ./videos).")
    parser.add_argument("--video_fps", type=int, default=30,
                        help="Video frame rate (default: 30).")
    parser.add_argument("--video_view", type=str, default="both",
                        choices=["corner", "gripper", "both"],
                        help="Camera view(s) to record (default: both).")
    args = parser.parse_args()

    # Determine video views
    if args.record_video:
        if args.video_view == 'both':
            video_views = ('corner', 'gripper')
        else:
            video_views = (args.video_view,)
    else:
        video_views = ()

    eval_config = {
        "num_eval_episodes": args.episodes,
        "max_episode_steps": args.max_steps,
        "seed": args.seed,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "env_view1_camera": "corner",
        "env_view2_camera": "gripperPOV",
        "peg_insert_side_v2_view1_camera": "corner2",
        "video_views": video_views,
    }
    evaluator = OCTEvaluator(eval_config)

    # Create video recorder if requested
    video_recorder = None
    if args.record_video:
        video_recorder = VideoRecorder(save_dir=args.video_dir, fps=args.video_fps)
        print(f"Video recording enabled: dir={args.video_dir}, "
              f"fps={args.video_fps}, views={video_views}")

    task_indices = parse_task_range(args.tasks)

    # Parse noise alphas
    noise_alphas = []
    if args.noise_alpha:
        noise_alphas = [float(a.strip()) for a in args.noise_alpha.split(',')]

    # Parse noise modalities (comma-separated, e.g. "vis1,state")
    noise_modalities = None
    if args.noise_modality:
        noise_modalities = sorted([m.strip() for m in args.noise_modality.split(',')])
        valid = ('vis1', 'vis2', 'state')
        for m in noise_modalities:
            if m not in valid:
                parser.error(f"Invalid noise modality '{m}'. Must be one of {valid}")

    # Determine which modality drops to run
    if args.drop_modality == 'all':
        drop_list = ['vis1', 'vis2', 'state', 'text']
    elif args.drop_modality:
        drop_list = [args.drop_modality]
    else:
        drop_list = [None]

    # Build list of (drop_modality, noise_modalities, noise_alpha) configs
    eval_configs = []
    if noise_modalities and noise_alphas:
        # Noise mode: run each alpha
        for alpha in noise_alphas:
            eval_configs.append((None, noise_modalities, alpha))
    else:
        # Drop mode (or plain eval)
        for drop in drop_list:
            eval_configs.append((drop, None, 0.0))

    def _eval_result_path(ckpt_path, drop, n_mods, n_alpha):
        """Compute the expected eval JSON path for a given config."""
        ckpt_dir = os.path.dirname(ckpt_path)
        ckpt_stem = os.path.basename(ckpt_path).replace('.pth', '')
        suffix = ""
        if drop:
            suffix += f"_drop_{drop}"
        if n_mods and n_alpha > 0:
            alpha_str = f"{n_alpha:g}".replace('.', 'p')
            noise_tag = "+".join(sorted(n_mods) if isinstance(n_mods, list) else [n_mods])
            suffix += f"_noise_{noise_tag}_a{alpha_str}"
        if args.seed != 101:
            suffix += f"_seed{args.seed}"
        return os.path.join(ckpt_dir, f"eval_{ckpt_stem}{suffix}.json")

    def _run_checkpoint(ckpt_path):
        for drop, n_mod, n_alpha in eval_configs:
            result_path = _eval_result_path(ckpt_path, drop, n_mod, n_alpha)
            if os.path.exists(result_path) and video_recorder is None:
                print(f"\nSkipping (already exists): {result_path}")
                continue
            if drop:
                print(f"\n{'#'*60}")
                print(f"# Modality Dropout: {drop}")
                print(f"{'#'*60}")
            if n_mod and n_alpha > 0:
                print(f"\n{'#'*60}")
                print(f"# Noise Injection: {n_mod}, α={n_alpha}")
                print(f"{'#'*60}")
            evaluator.evaluate_checkpoint(
                ckpt_path, task_indices,
                drop_modality=drop,
                noise_modality=n_mod, noise_alpha=n_alpha,
                video_recorder=video_recorder)

    if args.checkpoint:
        _run_checkpoint(args.checkpoint)
    elif args.scan_dir:
        scan_root = Path(args.scan_dir)
        found = sorted(scan_root.rglob(f"*_epoch_{args.epoch}.pth"))
        if not found:
            print(f"No checkpoints for epoch {args.epoch} found in {scan_root}")
            return
        print(f"Found {len(found)} checkpoints:")
        for p in found:
            print(f"  {p}")
        for p in found:
            print(f"\n{'='*60}")
            _run_checkpoint(str(p))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
