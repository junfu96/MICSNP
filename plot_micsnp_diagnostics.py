"""Regenerate MICSNP mechanism and ablation figures from saved experiment files.

Examples
--------
# Mechanism figures 3, 4 and 7 from one main run:
python plot_micsnp_diagnostics.py --diagnostics results/ETTh1/logs/h96/seed2026/mechanism_diagnostics.npz \
    --dataset ETTh1 --horizon 96 --out-dir image/ETTh1/h96/seed2026

# Structural and sensitivity composite figures 5 and 6:
python plot_micsnp_diagnostics.py --ablation-dir ablation/ETTh1 --dataset ETTh1 \
    --out-dir image/ablation/ETTh1

This script never plots published baseline numbers. Figures 3, 4 and 7 use
MICSNP's saved internal diagnostics; Figures 5 and 6 use MICSNP's own ablation
and sensitivity result tables.
"""
import argparse
import os
import numpy as np
import pandas as pd

from utils.visualization import (
    plot_interaction_heatmap,
    plot_compensation_heatmap,
    plot_joint_interaction_compensation,
    plot_structural_ablation_composite,
    plot_sensitivity_composite,
)


def main():
    parser = argparse.ArgumentParser(description="Regenerate MICSNP mechanism/ablation figures")
    parser.add_argument("--diagnostics", default=None, help="Path to mechanism_diagnostics.npz")
    parser.add_argument("--ablation-dir", default=None, help="Directory containing structural_summary.csv and sensitivity_summary.csv")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-vars", type=int, default=30)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    produced = []

    if args.diagnostics:
        if not os.path.isfile(args.diagnostics):
            raise FileNotFoundError(args.diagnostics)
        with np.load(args.diagnostics, allow_pickle=False) as archive:
            diagnostics = {key: archive[key] for key in archive.files}
        required = {"alpha_self", "alpha_inter", "interaction_attention", "message_norm", "neighbor_idx", "neighbor_mask"}
        missing = required.difference(diagnostics)
        if missing:
            raise ValueError("诊断文件缺少字段: {}".format(sorted(missing)))
        p = os.path.join(args.out_dir, "fig3_interaction_attention.png")
        plot_interaction_heatmap(p, diagnostics, args.dataset, args.horizon, max_vars=args.max_vars)
        produced.append(p)
        p = os.path.join(args.out_dir, "fig4_compensation_allocation.png")
        plot_compensation_heatmap(p, diagnostics, args.dataset, args.horizon, max_vars=max(args.max_vars, 40))
        produced.append(p)
        p = os.path.join(args.out_dir, "fig7_joint_mechanism.png")
        plot_joint_interaction_compensation(p, diagnostics, args.dataset, args.horizon, max_vars=min(args.max_vars, 24))
        produced.append(p)

    if args.ablation_dir:
        structural_path = os.path.join(args.ablation_dir, "structural_summary.csv")
        sensitivity_path = os.path.join(args.ablation_dir, "sensitivity_summary.csv")
        if os.path.isfile(structural_path):
            frame = pd.read_csv(structural_path)
            p = os.path.join(args.out_dir, "fig5_structural_ablation_composite.png")
            plot_structural_ablation_composite(p, frame, "{} | structural ablation".format(args.dataset))
            produced.append(p)
        if os.path.isfile(sensitivity_path):
            frame = pd.read_csv(sensitivity_path)
            p = os.path.join(args.out_dir, "fig6_parameter_sensitivity_composite.png")
            plot_sensitivity_composite(p, frame, "{} | parameter sensitivity".format(args.dataset))
            produced.append(p)
        if not os.path.isfile(structural_path) and not os.path.isfile(sensitivity_path):
            raise FileNotFoundError("{} 下没有 structural_summary.csv 或 sensitivity_summary.csv".format(args.ablation_dir))

    if not produced:
        parser.error("至少提供 --diagnostics 或 --ablation-dir")
    print("Generated figures:")
    for path in produced:
        print("  {}{}".format(path, " [created]" if os.path.isfile(path) else " [no valid data; skipped by plotter]"))


if __name__ == "__main__":
    main()
