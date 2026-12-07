"""
Compute 95% confidence intervals for all eval JSON results.

For aggregate (across 10 tasks × 50 episodes = 500 trials):
    Uses Wilson score interval on pooled binomial data.

For per-task (50 episodes each):
    Uses Wilson score interval per task.

No re-running of experiments needed.

Usage:
    python compute_ci.py                       # scan all outputs
    python compute_ci.py --dir outputs/mt10    # specific dir
    python compute_ci.py --paper               # output only paper-relevant data
"""

import json
import math
import os
import glob
import argparse
from collections import defaultdict


def wilson_ci(successes, n, z=1.96):
    """Compute Wilson score 95% confidence interval.

    Returns (lower, upper) in percentage points (0-100 scale).
    Handles edge cases (p=0, p=1) correctly.
    """
    if n == 0:
        return (0.0, 0.0)

    p_hat = successes / n
    z2 = z * z

    denom = 1 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denom
    margin = z * math.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n)) / denom

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)

    return (lower * 100, upper * 100)


def ci_half_width(successes, n, z=1.96):
    """Return the half-width of the 95% CI in percentage points.

    For display as value ± hw.
    Uses the normal approximation (close to Wilson for large n).
    """
    if n == 0:
        return 0.0
    p_hat = successes / n
    se = math.sqrt(p_hat * (1 - p_hat) / n)
    hw = z * se * 100  # convert to percentage points
    return hw


def load_eval_json(path):
    """Load an eval JSON, return per-task results and metadata."""
    try:
        with open(path, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return None

    aggregate = data.get('_aggregate', {})
    task_results = {}
    for key, val in data.items():
        if key.startswith('_'):
            continue
        task_results[key] = {
            'success_rate': val['success_rate'],
            'episodes_run': val.get('episodes_run', 50),
            'successful_episodes': val.get('successful_episodes',
                                           round(val['success_rate'] * val.get('episodes_run', 50) / 100)),
        }

    return {
        'path': path,
        'tasks': task_results,
        'aggregate': aggregate,
    }


def compute_aggregate_ci(task_results):
    """Compute aggregate success rate and 95% CI from pooled trials.

    Pools all episodes across all tasks as independent Bernoulli trials.
    Returns (mean_pct, ci_lower_pct, ci_upper_pct, half_width_pct, total_n, total_successes).
    """
    total_n = sum(v['episodes_run'] for v in task_results.values())
    total_successes = sum(v['successful_episodes'] for v in task_results.values())

    if total_n == 0:
        return (0.0, 0.0, 0.0, 0.0, 0, 0)

    mean_pct = total_successes / total_n * 100
    lower, upper = wilson_ci(total_successes, total_n)
    hw = ci_half_width(total_successes, total_n)

    return (mean_pct, lower, upper, hw, total_n, total_successes)


def scan_eval_jsons(base_dir):
    """Find all eval JSON files under base_dir."""
    pattern = os.path.join(base_dir, '**', 'eval_*.json')
    return sorted(glob.glob(pattern, recursive=True))


def parse_eval_filename(path):
    """Extract benchmark info from directory path."""
    parts = path.replace('\\', '/').split('/')
    benchmark = None
    for p in parts:
        if p.startswith('mt10') or p.startswith('mt50'):
            benchmark = p
            break
    return benchmark


def get_condition(agg):
    """Extract condition string from aggregate metadata."""
    drop = agg.get('drop_modality', None)
    noise_mod = agg.get('noise_modality', None)
    noise_alpha = agg.get('noise_alpha', 0.0)

    if drop:
        return f'drop_{drop}'
    elif noise_mod and noise_alpha and noise_alpha > 0:
        mod_str = '+'.join(noise_mod) if isinstance(noise_mod, list) else str(noise_mod)
        return f'noise_{mod_str}_a{noise_alpha}'
    else:
        return 'baseline'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='outputs', help='Base directory to scan')
    parser.add_argument('--paper', action='store_true', help='Output only paper-relevant tables')
    args = parser.parse_args()

    json_files = scan_eval_jsons(args.dir)
    print(f"Found {len(json_files)} eval JSON files\n")

    # Process all files
    all_results = []
    corrupted = []

    for jf in json_files:
        data = load_eval_json(jf)
        if data is None:
            corrupted.append(jf)
            continue

        agg = data['aggregate']
        benchmark = parse_eval_filename(jf)
        experiment = agg.get('experiment_name', 'unknown')
        condition = get_condition(agg)

        # Aggregate CI
        mean_pct, ci_lo, ci_hi, hw, total_n, total_succ = compute_aggregate_ci(data['tasks'])

        # Per-task CIs
        per_task_ci = {}
        for task, vals in data['tasks'].items():
            n = vals['episodes_run']
            k = vals['successful_episodes']
            lo, hi = wilson_ci(k, n)
            thw = ci_half_width(k, n)
            per_task_ci[task] = {
                'sr': vals['success_rate'],
                'n': n,
                'k': k,
                'ci_lo': lo,
                'ci_hi': hi,
                'hw': thw,
            }

        entry = {
            'experiment': experiment,
            'benchmark': benchmark,
            'condition': condition,
            'mean': mean_pct,
            'ci_lo': ci_lo,
            'ci_hi': ci_hi,
            'hw': hw,
            'total_n': total_n,
            'total_successes': total_succ,
            'per_task': per_task_ci,
            'path': jf,
        }
        all_results.append(entry)

    if corrupted:
        print(f"Corrupted files ({len(corrupted)}):")
        for c in corrupted:
            print(f"  {c}")
        print()

    # Group by benchmark
    by_benchmark = defaultdict(list)
    for r in all_results:
        by_benchmark[r['benchmark'] or 'unknown'].append(r)

    # ============================================================
    # COMPREHENSIVE OUTPUT
    # ============================================================

    print("=" * 90)
    print("  ALL RESULTS: Aggregate Success Rate with 95% Wilson CI")
    print("  (n = tasks × 50 episodes per task)")
    print("=" * 90)

    for benchmark in sorted(by_benchmark.keys()):
        entries = by_benchmark[benchmark]

        # Group by condition
        by_condition = defaultdict(list)
        for e in entries:
            by_condition[e['condition']].append(e)

        print(f"\n{'─'*90}")
        print(f"  Benchmark: {benchmark}")
        print(f"{'─'*90}")

        for condition in sorted(by_condition.keys()):
            cond_entries = sorted(by_condition[condition], key=lambda x: x['experiment'])
            print(f"\n  [{condition}]")
            print(f"  {'Experiment':<25} {'Mean%':>7} {'95% CI':>18} {'±hw':>7} {'n':>5} {'k':>5}")
            for e in cond_entries:
                print(f"  {e['experiment']:<25} {e['mean']:>6.1f}% "
                      f"[{e['ci_lo']:>5.1f}, {e['ci_hi']:>5.1f}] "
                      f"±{e['hw']:>4.1f}  {e['total_n']:>5} {e['total_successes']:>5}")

    # ============================================================
    # PAPER-SPECIFIC TABLES
    # ============================================================

    print(f"\n\n{'='*90}")
    print("  PAPER TABLE VALUES: mean ± CI_hw (95% Wilson)")
    print(f"{'='*90}")

    def find(benchmark, experiment, condition='baseline'):
        """Find a specific result entry."""
        for r in all_results:
            if (r['benchmark'] == benchmark and
                r['experiment'] == experiment and
                r['condition'] == condition):
                return r
        return None

    def fmt(r):
        """Format as 'mean ± hw'."""
        if r is None:
            return "N/A"
        return f"{r['mean']:.1f} ± {r['hw']:.1f}"

    def fmt_latex(r, bold=False):
        """Format for LaTeX as 'mean{\\tiny$\\pm$hw}'."""
        if r is None:
            return "N/A"
        hw_str = f"{r['hw']:.1f}"
        mean_str = f"{r['mean']:.1f}"
        if bold:
            return f"\\textbf{{{mean_str}}}{{\\tiny$\\pm${hw_str}}}"
        return f"{mean_str}{{\\tiny$\\pm${hw_str}}}"

    # --- Table III: Per-task, 100% data, all 6 methods ---
    methods_order = ['orthogonal_hard', 'concat_none', 'orthogonal_soft',
                     'orthogonal_hard_soft', 'sequential_none', 'sum_noorth_none']
    method_labels = {
        'orthogonal_hard': 'OCT-Hard',
        'concat_none': 'Concat',
        'orthogonal_soft': 'OCT-Soft',
        'orthogonal_hard_soft': 'Hard+Soft',
        'sequential_none': 'Sequential',
        'sum_noorth_none': 'Sum-NoOrth',
    }

    print("\n--- Table III: Per-task (100% data) - Avg row ---")
    print(f"  {'Method':<20} {'Mean%':>7} {'±CI':>7} {'LaTeX':>35}")
    for m in methods_order:
        r = find('mt10', m)
        if r:
            print(f"  {method_labels[m]:<20} {r['mean']:>6.1f}% ±{r['hw']:>4.1f}  {fmt_latex(r)}")

    # Per-task CIs for Table III
    print("\n  Per-task Wilson 95% CI (n=50 each):")
    task_order = ['reach-v2', 'push-v2', 'pick-place-v2', 'door-open-v2',
                  'drawer-open-v2', 'drawer-close-v2', 'button-press-topdown-v2',
                  'peg-insert-side-v2', 'window-open-v2', 'window-close-v2']

    r0 = find('mt10', 'orthogonal_soft')
    if r0:
        print(f"  {'Task':<30} {'SR%':>6} {'CI':>16} {'±hw':>6}")
        for t in task_order:
            if t in r0['per_task']:
                tc = r0['per_task'][t]
                print(f"  {t:<30} {tc['sr']:>5.1f}% [{tc['ci_lo']:>5.1f},{tc['ci_hi']:>5.1f}] ±{tc['hw']:>4.1f}")

    # --- Table: Data efficiency (all fracs) ---
    print("\n--- Data Efficiency: All methods × all fracs ---")
    fracs = [('mt10_frac10', '10%'), ('mt10_frac20', '20%'),
             ('mt10_frac80', '80%'), ('mt10', '100%')]

    header = f"  {'Method':<20}"
    for _, label in fracs:
        header += f" {label:>12}"
    print(header)

    for m in methods_order:
        row = f"  {method_labels[m]:<20}"
        for bm, _ in fracs:
            r = find(bm, m)
            if r:
                row += f" {r['mean']:>5.1f}±{r['hw']:<5.1f}"
            else:
                row += f" {'N/A':>12}"
        print(row)

    # --- Table noise_vis1 (frac20) ---
    print("\n--- Table: Noise vis1 (frac20) ---")
    noise_alphas = ['baseline', 'noise_vis1_a0.1', 'noise_vis1_a0.3', 'noise_vis1_a0.5', 'noise_vis1_a1.0']
    noise_labels = ['baseline', 'α=0.1', 'α=0.3', 'α=0.5', 'α=1.0']
    noise_methods = ['orthogonal_soft', 'orthogonal_hard', 'concat_none']

    print(f"  {'Condition':<15}", end='')
    for m in noise_methods:
        print(f" {method_labels[m]:>18}", end='')
    print()

    for cond, label in zip(noise_alphas, noise_labels):
        print(f"  {label:<15}", end='')
        for m in noise_methods:
            r = find('mt10_frac20', m, cond)
            if r:
                print(f" {r['mean']:>5.1f}±{r['hw']:<10.1f}", end='')
            else:
                print(f" {'N/A':>18}", end='')
        print()

    # --- Table drop (frac20) ---
    print("\n--- Table: Drop modality (frac20) ---")
    drop_conds = ['baseline', 'drop_vis1', 'drop_vis2', 'drop_state']
    drop_labels = ['baseline', 'vis1', 'vis2', 'state']
    drop_methods = ['orthogonal_soft', 'orthogonal_hard', 'concat_none']

    print(f"  {'Drop':<15}", end='')
    for m in drop_methods:
        print(f" {method_labels[m]:>18}", end='')
    print()

    for cond, label in zip(drop_conds, drop_labels):
        print(f"  {label:<15}", end='')
        for m in drop_methods:
            r = find('mt10_frac20', m, cond)
            if r:
                print(f" {r['mean']:>5.1f}±{r['hw']:<10.1f}", end='')
            else:
                print(f" {'N/A':>18}", end='')
        print()

    # --- Table ablation2 (frac20) ---
    print("\n--- Table: Orthogonality ablation (frac20 baselines) ---")
    abl2_methods = ['sum_noorth_none', 'orthogonal_soft', 'orthogonal_hard', 'orthogonal_hard_soft']
    abl2_labels = {'sum_noorth_none': 'Sum-NoOrth (none)', 'orthogonal_soft': 'OCT-Soft',
                   'orthogonal_hard': 'OCT-Hard', 'orthogonal_hard_soft': 'Hard+Soft'}
    fracs_abl2 = [('mt10_frac10', '5 traj'), ('mt10_frac20', '10 traj'),
                  ('mt10_frac80', '40 traj'), ('mt10', '50 traj')]

    print(f"  {'Method':<25}", end='')
    for _, label in fracs_abl2:
        print(f" {label:>12}", end='')
    print()

    for m in abl2_methods:
        print(f"  {abl2_labels[m]:<25}", end='')
        for bm, _ in fracs_abl2:
            r = find(bm, m)
            if r:
                print(f" {r['mean']:>5.1f}±{r['hw']:<5.1f}", end='')
            else:
                print(f" {'N/A':>12}", end='')
        print()

    # --- Table robust_all (frac20, all 6 methods) ---
    print("\n--- Table: All 6 methods robustness (frac20) ---")
    robust_conds = ['baseline', 'drop_vis1', 'drop_vis2', 'noise_vis1_a0.1', 'noise_vis1_a0.3']
    robust_labels = ['baseline', 'drop vis1', 'drop vis2', 'noise α=0.1', 'noise α=0.3']

    print(f"  {'Condition':<15}", end='')
    for m in methods_order:
        print(f" {method_labels[m]:>12}", end='')
    print()

    for cond, label in zip(robust_conds, robust_labels):
        print(f"  {label:<15}", end='')
        for m in methods_order:
            r = find('mt10_frac20', m, cond)
            if r:
                print(f" {r['mean']:>5.1f}±{r['hw']:<5.1f}", end='')
            else:
                print(f" {'---':>12}", end='')
        print()

    # --- Table aug (frac20_modrop) ---
    print("\n--- Table: Modality Dropout Augmentation (frac20_modrop) ---")
    aug_methods = ['orthogonal_soft', 'concat_none', 'sequential_none']
    aug_conds = ['baseline', 'drop_vis1', 'drop_vis2', 'drop_state', 'drop_text']
    aug_labels = ['baseline', 'drop vis1', 'drop vis2', 'drop state', 'drop text']

    print(f"  {'Condition':<15}", end='')
    for m in aug_methods:
        print(f" {method_labels[m]:>15}", end='')
    print()

    for cond, label in zip(aug_conds, aug_labels):
        print(f"  {label:<15}", end='')
        for m in aug_methods:
            r = find('mt10_frac20_modrop', m, cond)
            if r:
                print(f" {r['mean']:>5.1f}±{r['hw']:<8.1f}", end='')
            else:
                print(f" {'---':>15}", end='')
        print()

    # ============================================================
    # LATEX-READY OUTPUT
    # ============================================================
    print(f"\n\n{'='*90}")
    print("  LATEX SNIPPETS (copy-paste ready)")
    print(f"{'='*90}")

    # Generate all the CI values needed for paper replacement
    print("\n  Format: value{\\tiny$\\pm$hw}")
    print("  (hw = half-width of 95% Wilson CI)\n")

    all_needed = []

    # Collect every unique (benchmark, experiment, condition) used in paper
    paper_data = []

    # Table III: mt10 baselines
    for m in methods_order:
        r = find('mt10', m)
        if r:
            paper_data.append(('Table III', method_labels[m], 'mt10 baseline', r))

    # Tables in Results: various conditions
    for bm in ['mt10_frac10', 'mt10_frac20', 'mt10_frac80', 'mt10', 'mt10_frac20_modrop']:
        for e in by_benchmark.get(bm, []):
            paper_data.append(('Various', f"{method_labels.get(e['experiment'], e['experiment'])}",
                             f"{bm} {e['condition']}", e))

    for table, method, desc, r in paper_data:
        print(f"  {desc:<45} {method:<15}: {r['mean']:>6.1f}% ± {r['hw']:.1f}")


if __name__ == '__main__':
    main()
