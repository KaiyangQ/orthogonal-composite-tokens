"""
Main training entry point for OCT experiments.

Requires precomputed features (run precompute_features.py first).

Usage:
    # Run a single experiment on MT10:
    python train.py --experiment orthogonal_hard --benchmark mt10

    # Run all Ablation-1 experiments:
    python train.py --experiment ablation1 --benchmark mt10

    # Run ALL experiments:
    python train.py --experiment all --benchmark mt10

    # List available experiments:
    python train.py --list

    # Resume from checkpoint:
    python train.py --resume outputs/mt10/orthogonal_hard/checkpoints/orthogonal_hard_epoch_50_interrupted.pth

Output structure:
    outputs/{benchmark}/{token_type}_{ortho_method}/
        checkpoints/
            {token_type}_{ortho_method}_epoch_{N}.pth
        logs/
            train.log
            config.json
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    get_config, list_experiments,
    ABLATION1_EXPERIMENTS, ABLATION2_EXPERIMENTS, ALL_EXPERIMENTS,
    DROPOUT_EXPERIMENTS,
)
from training.trainer import OCTTrainer


def main():
    parser = argparse.ArgumentParser(
        description="OCT: Four-Modality Orthogonal Composite Token Experiments"
    )
    parser.add_argument(
        "--experiment", type=str, default=None,
        help="Experiment name, 'ablation1', 'ablation2', 'all', or a specific name. "
             "Use --list to see all options.",
    )
    parser.add_argument(
        "--benchmark", type=str, default="mt10",
        choices=["mt10", "mt50"],
        help="Benchmark: mt10 (10 tasks) or mt50 (50 tasks). Default: mt10",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all available experiments and exit.",
    )
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of epochs.")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory.")
    parser.add_argument("--data_fraction", type=float, default=None,
                        help="Fraction of training data to use (0.0-1.0). "
                             "E.g., 0.2 = 20%% of episodes per task.")
    parser.add_argument("--mod_dropout", type=float, default=None,
                        help="Modality dropout probability during training (0.0-1.0). "
                             "Each of vis1/vis2/state is independently zeroed per sample "
                             "with this probability. Text is never dropped. "
                             "Outputs go to mt10_modrop/ to avoid overwriting baselines. "
                             "Recommended: 0.15")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from.")

    args = parser.parse_args()

    if args.list:
        list_experiments()
        return

    if args.experiment is None and args.resume is None:
        parser.print_help()
        print("\nError: --experiment is required. Use --list to see available options.")
        return

    # Handle --resume (single experiment only)
    if args.resume:
        from utils import load_checkpoint
        ckpt = load_checkpoint(args.resume, device='cpu')
        exp_name = ckpt['experiment_name']
        benchmark_full = ckpt.get('benchmark', args.benchmark)
        # Strip _fracXX suffix for get_config (it only knows 'mt10'/'mt50')
        import re
        benchmark_base = re.sub(r'_frac\d+$', '', benchmark_full)

        print(f"\n{'#' * 70}")
        print(f"#  Resuming experiment: {exp_name}  (from epoch {ckpt['epoch']})")
        print(f"{'#' * 70}\n")

        config = get_config(exp_name, benchmark=benchmark_base)
        config['benchmark'] = benchmark_full  # restore full name with _fracXX
        # Restore data_fraction from benchmark name if present
        frac_match = re.search(r'_frac(\d+)$', benchmark_full)
        if frac_match:
            config['data_fraction'] = int(frac_match.group(1)) / 100.0
        if args.epochs is not None:
            config['num_epochs'] = args.epochs
        if args.batch_size is not None:
            config['batch_size'] = args.batch_size
        if args.output_dir is not None:
            config['output_dir'] = args.output_dir
        if args.data_fraction is not None:
            config['data_fraction'] = args.data_fraction
            frac_pct = int(args.data_fraction * 100)
            config['benchmark'] = f"{benchmark_base}_frac{frac_pct}"

        trainer = OCTTrainer(config)
        resume_epoch, best_loss, best_epoch = trainer.resume_from_checkpoint(args.resume)
        trainer.train(resume_epoch=resume_epoch,
                      resume_best_loss=best_loss,
                      resume_best_epoch=best_epoch)

        print(f"\nResumed experiment '{exp_name}' finished.\n")
        return

    # Determine which experiments to run
    if args.experiment == "all":
        experiments = ALL_EXPERIMENTS
    elif args.experiment == "ablation1":
        experiments = ABLATION1_EXPERIMENTS
    elif args.experiment == "ablation2":
        experiments = ABLATION2_EXPERIMENTS
    elif args.experiment == "ablation_dropout":
        experiments = DROPOUT_EXPERIMENTS
    else:
        experiments = [args.experiment]

    # Run experiments
    total = len(experiments)
    for i, exp_name in enumerate(experiments, 1):
        print(f"\n{'#' * 70}")
        print(f"#  Running experiment {i}/{total}: {exp_name}")
        print(f"{'#' * 70}\n")

        try:
            config = get_config(exp_name, benchmark=args.benchmark)
        except ValueError as e:
            print(f"Error: {e}")
            continue

        # Apply overrides
        if args.epochs is not None:
            config['num_epochs'] = args.epochs
        if args.batch_size is not None:
            config['batch_size'] = args.batch_size
        if args.output_dir is not None:
            config['output_dir'] = args.output_dir
        if args.data_fraction is not None:
            config['data_fraction'] = args.data_fraction
            # Separate output dir so results don't overwrite full-data runs
            frac_pct = int(args.data_fraction * 100)
            config['benchmark'] = f"{config['benchmark']}_frac{frac_pct}"
        if args.mod_dropout is not None:
            config['modality_dropout_prob'] = args.mod_dropout
            # Separate output dir so modrop runs don't overwrite baseline runs
            base_bm = config['benchmark']
            config['benchmark'] = f"{base_bm}_modrop"
            print(f"  [modality dropout] p={args.mod_dropout:.2f} "
                  f"-> outputs saved to {config['benchmark']}/")


        trainer = OCTTrainer(config)
        trainer.train()

        print(f"\nExperiment '{exp_name}' ({i}/{total}) finished.\n")

    bm = config.get('benchmark', args.benchmark)
    print("\n" + "=" * 70)
    print("  ALL EXPERIMENTS COMPLETE")
    print("=" * 70)
    print(f"Results are in: {config.get('output_dir', './outputs')}/{bm}/")


if __name__ == "__main__":
    main()
