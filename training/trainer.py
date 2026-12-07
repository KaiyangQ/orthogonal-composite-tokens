"""
Trainer for Composite Token Policy experiments.

Supports two modes:
  - Precomputed (default): uses PrecomputedTokenPolicy + PrecomputedDataset
    Frozen ResNet/CLIP features loaded from disk. Fast training, fair comparison.
  - Legacy end-to-end: uses CompositeTokenPolicy + OCTDataset
    Full model with ResNet + CLIP. Slower, used for legacy checkpoints.

Output structure:
    outputs/{benchmark}/{token_type}_{ortho_method}/checkpoints/{exp}_epoch_{N}.pth
    outputs/{benchmark}/{token_type}_{ortho_method}/logs/train.log
"""
import torch
import torch.nn as nn
import os
import json
import math
from tqdm.auto import tqdm

from models import PrecomputedTokenPolicy
from data import get_precomputed_dataloader
from utils import (
    seed_everything,
    save_checkpoint,
    calculate_gradient_norm,
    MetricsTracker,
    get_experiment_name,
    get_checkpoint_dir,
    get_log_dir,
    setup_logger,
)


class OCTTrainer:
    """Trainer for all OCT experiments (precomputed features)."""

    def __init__(self, config: dict):
        self.config = config
        self.device = config['device']
        self.exp_name = get_experiment_name(config)

        seed_everything(config['seed'])

        # Logger
        self.logger = setup_logger(config)
        self.logger.info("=" * 60)
        self.logger.info(f"Experiment: {self.exp_name}")
        self.logger.info(f"  token_type  = {config['token_type']}")
        self.logger.info(f"  ortho_method= {config['ortho_method']}")
        self.logger.info(f"  benchmark   = {config.get('benchmark', 'mt10')}")
        self.logger.info(f"  mode        = precomputed (frozen encoders)")
        self.logger.info("=" * 60)

        # Save config JSON beside logs
        log_dir = get_log_dir(config)
        os.makedirs(log_dir, exist_ok=True)
        cfg_path = os.path.join(log_dir, "config.json")
        with open(cfg_path, 'w') as f:
            json.dump({k: str(v) if not isinstance(v, (int, float, bool, str, list)) else v
                       for k, v in config.items()}, f, indent=2)
        self.logger.info(f"Config saved to {cfg_path}")

        # Model (no ResNet/CLIP inside)
        self.model = PrecomputedTokenPolicy(config).to(self.device)

        # Optimizer
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 1e-6),
        )

        # Loss
        self.action_loss_fn = nn.MSELoss()
        self.ortho_loss_weight = config.get('ortho_loss_weight', 0.01)

        # Metrics
        self.metrics = MetricsTracker()

        # Checkpoint dir
        ckpt_dir = get_checkpoint_dir(config)
        os.makedirs(ckpt_dir, exist_ok=True)
        self.logger.info(f"Checkpoints -> {ckpt_dir}")

    # ------------------------------------------------------------------
    def setup_dataloader(self):
        self.dataloader = get_precomputed_dataloader(self.config)

        total_steps = len(self.dataloader) * self.config['num_epochs']
        warmup_steps = min(500, total_steps // 10)

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / max(1, warmup_steps)
            progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda
        )
        self.logger.info(f"DataLoader: {len(self.dataloader)} batches/epoch, "
                         f"{total_steps} total steps")

    # ------------------------------------------------------------------
    def _apply_modality_dropout(self, vis1, vis2, state, text):
        """
        Per-sample modality dropout augmentation.

        Each of vis1, vis2, state is independently zeroed out for a sample
        with probability modality_dropout_prob. Text (task description) is
        never dropped — it is meta-information, not a sensor.

        Shapes:
            vis1, vis2 : (B, T, 512)
            state      : (B, T, 39)
            text       : (B, 512)
        """
        p = self.config.get('modality_dropout_prob', 0.0)
        if p <= 0.0:
            return vis1, vis2, state, text
        B, dev = vis1.shape[0], vis1.device
        vis1  = vis1  * (torch.rand(B, 1, 1, device=dev) > p).float()
        vis2  = vis2  * (torch.rand(B, 1, 1, device=dev) > p).float()
        state = state * (torch.rand(B, 1, 1, device=dev) > p).float()
        return vis1, vis2, state, text

    # ------------------------------------------------------------------
    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        self.metrics.reset()

        pbar = tqdm(self.dataloader,
                    desc=f"Epoch {epoch+1}/{self.config['num_epochs']}",
                    leave=False)

        for batch in pbar:
            vis1_feat, vis2_feat, states, gt_actions, text_feat = batch

            vis1_feat  = vis1_feat.to(self.device, non_blocking=True)
            vis2_feat  = vis2_feat.to(self.device, non_blocking=True)
            states     = states.to(self.device, non_blocking=True)
            gt_actions = gt_actions.to(self.device, non_blocking=True)
            text_feat  = text_feat.to(self.device, non_blocking=True)

            # Modality dropout augmentation (no-op if modality_dropout_prob == 0)
            vis1_feat, vis2_feat, states, text_feat = self._apply_modality_dropout(
                vis1_feat, vis2_feat, states, text_feat
            )

            # Forward
            pred_actions, ortho_loss = self.model(
                vis1_feat, vis2_feat, states, text_feat
            )

            # Losses
            action_loss = self.action_loss_fn(pred_actions, gt_actions)
            total_loss = action_loss
            ortho_val = 0.0

            if ortho_loss is not None:
                # Ortho warmup: linearly ramp weight from 0 to target over N epochs
                warmup_epochs = self.config.get('ortho_warmup_epochs', 0)
                if warmup_epochs > 0 and epoch < warmup_epochs:
                    effective_weight = self.ortho_loss_weight * (epoch / warmup_epochs)
                else:
                    effective_weight = self.ortho_loss_weight
                total_loss = total_loss + effective_weight * ortho_loss
                ortho_val = ortho_loss.item()

            # Backward
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config['gradient_clip_val'])
            grad_norm = calculate_gradient_norm(self.model)
            self.optimizer.step()
            self.lr_scheduler.step()

            # Metrics
            self.metrics.update(
                total_loss=total_loss.item(),
                action_loss=action_loss.item(),
                ortho_loss=ortho_val,
                grad_norm=grad_norm,
                lr=self.lr_scheduler.get_last_lr()[0],
            )

            pbar.set_postfix({
                "Loss": f"{total_loss.item():.4f}",
                "ActL": f"{action_loss.item():.4f}",
                "OrtL": f"{ortho_val:.4f}",
            })

        return self.metrics.get_averages()

    # ------------------------------------------------------------------
    def _save_ckpt(self, epoch, epoch_metrics, best_loss, best_epoch, tag=None):
        """Helper to save a checkpoint with consistent metadata."""
        path = save_checkpoint(
            self.model, self.optimizer, epoch, self.config,
            extra={
                'epoch_metrics': epoch_metrics,
                'best_loss': best_loss,
                'best_epoch': best_epoch,
                'lr_scheduler_state': self.lr_scheduler.state_dict(),
                'precomputed': True,
            },
            tag=tag,
        )
        self.logger.info(f"Checkpoint saved: {path}")
        return path

    # ------------------------------------------------------------------
    def resume_from_checkpoint(self, ckpt_path: str):
        """Load model, optimizer, scheduler state from a checkpoint and return resume epoch."""
        from utils import load_checkpoint
        ckpt = load_checkpoint(ckpt_path, device=self.device)

        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        resume_epoch = ckpt['epoch']
        best_loss = ckpt.get('best_loss', float('inf'))
        best_epoch = ckpt.get('best_epoch', 0)

        self.logger.info(f"Resumed from {ckpt_path} (epoch {resume_epoch}, "
                         f"best_loss={best_loss:.6f} @ epoch {best_epoch})")

        self._resume_scheduler_state = ckpt.get('lr_scheduler_state', None)

        return resume_epoch, best_loss, best_epoch

    # ------------------------------------------------------------------
    def train(self, resume_epoch: int = 0,
              resume_best_loss: float = None,
              resume_best_epoch: int = 0):
        self.logger.info("Starting training ...")
        self.setup_dataloader()

        # Restore LR scheduler state if resuming
        if hasattr(self, '_resume_scheduler_state') and self._resume_scheduler_state is not None:
            self.lr_scheduler.load_state_dict(self._resume_scheduler_state)
            self.logger.info("LR scheduler state restored.")

        save_every = self.config.get('save_every', 50)
        best_loss = resume_best_loss if resume_best_loss is not None else float('inf')
        best_epoch = resume_best_epoch
        last_epoch_metrics = {}

        try:
            for epoch in range(resume_epoch, self.config['num_epochs']):
                epoch_metrics = self.train_epoch(epoch)
                last_epoch_metrics = epoch_metrics

                # Log
                log_parts = [f"Epoch {epoch+1:>4d}"]
                for k, v in epoch_metrics.items():
                    log_parts.append(f"{k}={v:.6f}")
                self.logger.info(" | ".join(log_parts))

                # Track best loss
                current_loss = epoch_metrics['action_loss']
                if current_loss < best_loss:
                    best_loss = current_loss
                    best_epoch = epoch + 1
                    self.logger.info(f"*** New best loss: {best_loss:.6f} at epoch {best_epoch} ***")

                # Save checkpoint periodically
                if (epoch + 1) % save_every == 0 or (epoch + 1) == self.config['num_epochs']:
                    self._save_ckpt(epoch + 1, epoch_metrics, best_loss, best_epoch)

        except KeyboardInterrupt:
            current_epoch = epoch + 1
            self.logger.info(f"\nTraining interrupted at epoch {current_epoch}. Saving checkpoint ...")
            self._save_ckpt(current_epoch, last_epoch_metrics, best_loss, best_epoch,
                            tag="interrupted")
            self.logger.info(f"Interrupted checkpoint saved. "
                             f"Resume with: --resume <checkpoint_path>")
            return

        self.logger.info(f"Training complete. Best action_loss: {best_loss:.6f} at epoch {best_epoch}")
