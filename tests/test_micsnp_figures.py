import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.micsnp_v2 import build_model
from utils.data import build_sparse_graph
from torch.utils.data import DataLoader, TensorDataset
from utils.engine import _evaluate
from utils.visualization import (
    plot_interaction_heatmap,
    plot_compensation_heatmap,
    plot_joint_interaction_compensation,
    plot_structural_ablation_composite,
    plot_sensitivity_composite,
)


class MICSNPFigureTest(unittest.TestCase):
    def test_model_exports_mechanism_diagnostics_and_figures_3_4_7(self):
        n_vars, input_len = 6, 12
        corr = np.random.RandomState(3).uniform(-0.8, 0.8, (n_vars, n_vars)).astype(np.float32)
        corr = (corr + corr.T) / 2.0
        np.fill_diagonal(corr, 0.0)
        graph = build_sparse_graph(corr, neighbors=3, threshold=0.0)
        model = build_model(
            input_len, 5, n_vars, graph,
            {"neurons": 8, "heads": 4, "dropout": 0.0,
             "use_temporal_encoder": True, "interaction_mode": "dynamic",
             "interaction_prior_strength": 0.5, "compensation_strength": 1.0,
             "allocation_prior": 0.5}, {})
        x = torch.randn(2, input_len, n_vars)
        _, aux = model(x, return_aux=True)
        diag = aux["diagnostics"]
        self.assertEqual(diag["alpha_self"].shape, (input_len, n_vars))
        self.assertEqual(diag["alpha_inter"].shape, (input_len, n_vars))
        self.assertEqual(diag["interaction_attention"].shape, (input_len, n_vars, graph[0].shape[1]))
        self.assertEqual(diag["message_norm"].shape, (input_len, n_vars))
        with tempfile.TemporaryDirectory() as tmp:
            plot_interaction_heatmap(os.path.join(tmp, "fig3.png"), diag, "synthetic", 5)
            plot_compensation_heatmap(os.path.join(tmp, "fig4.png"), diag, "synthetic", 5)
            plot_joint_interaction_compensation(os.path.join(tmp, "fig7.png"), diag, "synthetic", 5)
            for name in ("fig3.png", "fig4.png", "fig7.png"):
                self.assertTrue(os.path.isfile(os.path.join(tmp, name)))
                self.assertGreater(os.path.getsize(os.path.join(tmp, name)), 1000)

    def test_evaluation_collects_diagnostics_only_when_requested(self):
        n_vars, input_len = 6, 12
        corr = np.random.RandomState(5).uniform(-0.8, 0.8, (n_vars, n_vars)).astype(np.float32)
        corr = (corr + corr.T) / 2.0
        np.fill_diagonal(corr, 0.0)
        graph = build_sparse_graph(corr, neighbors=3, threshold=0.0)
        model = build_model(
            input_len, 5, n_vars, graph,
            {"neurons": 8, "heads": 4, "dropout": 0.0,
             "use_temporal_encoder": True, "interaction_mode": "dynamic",
             "interaction_prior_strength": 0.5, "compensation_strength": 1.0,
             "allocation_prior": 0.5}, {})
        x = torch.randn(2, input_len, n_vars)
        y = torch.randn(2, 5, n_vars)
        loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
        _, _, _, no_aux = _evaluate(model, loader, np.zeros(n_vars), np.ones(n_vars),
                                    torch.device("cpu"), collect_sample=True,
                                    collect_diagnostics=False)
        self.assertEqual(no_aux, {})
        _, _, _, with_aux = _evaluate(model, loader, np.zeros(n_vars), np.ones(n_vars),
                                      torch.device("cpu"), collect_sample=True,
                                      collect_diagnostics=True)
        self.assertIn("diagnostics", with_aux)
        self.assertEqual(with_aux["diagnostics"]["alpha_inter"].shape, (input_len, n_vars))

    def test_figures_5_and_6_from_summary_tables(self):
        structural = pd.DataFrame([
            {"variant": v, "horizon": h, "MSE_mean": m, "MSE_std": 0.01}
            for h in (96, 192)
            for v, m in (("Full", 0.20), ("w_o_interaction_comp", 0.23), ("w_o_temporal_encoder", 0.25))
        ])
        sensitivity = pd.DataFrame([
            {"parameter_group": g, "parameter_name": g, "parameter_value": str(v),
             "horizon": h, "MSE_mean": 0.2 + 0.001 * float(v), "MSE_std": 0.005}
            for g, vals in (("neurons", (4, 8, 16)), ("neighbors", (4, 8, 16)))
            for h in (96, 192) for v in vals
        ])
        with tempfile.TemporaryDirectory() as tmp:
            plot_structural_ablation_composite(os.path.join(tmp, "fig5.png"), structural)
            plot_sensitivity_composite(os.path.join(tmp, "fig6.png"), sensitivity)
            for name in ("fig5.png", "fig6.png"):
                self.assertTrue(os.path.isfile(os.path.join(tmp, name)))
                self.assertGreater(os.path.getsize(os.path.join(tmp, name)), 1000)


if __name__ == "__main__":
    unittest.main()
