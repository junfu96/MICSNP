import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.micsnp_v2 import build_model
from utils.data import build_sparse_graph, ForecastWindowDataset


class MICSNPSmokeTest(unittest.TestCase):
    def setUp(self):
        np.random.seed(7)
        self.n_vars = 6
        self.neurons = 8
        corr = np.random.uniform(-0.9, 0.9, (self.n_vars, self.n_vars)).astype(np.float32)
        corr = (corr + corr.T) / 2
        np.fill_diagonal(corr, 0)
        self.graph = build_sparse_graph(corr, 3, 0.0)

    def test_all_structural_variants_forward_backward(self):
        variants = [
            {},
            {"use_inter_comp": False},
            {"use_self_comp": False},
            {"use_interaction": False, "use_inter_comp": False},
            {"interaction_mode": "static_pearson"},
        ]
        for variant in variants:
            model = build_model(12, 5, self.n_vars, self.graph,
                                {"neurons": self.neurons, "heads": 4, "dropout": 0.1,
                                 "use_temporal_encoder": True, "interaction_mode": "dynamic",
                                 "interaction_prior_strength": 0.5, "compensation_strength": 1.0,
                                 "allocation_prior": 0.5}, variant)
            x = torch.randn(2, 12, self.n_vars)
            y = model(x)
            self.assertEqual(tuple(y.shape), (2, 5, self.n_vars))
            loss = y.square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())

    def test_window_boundaries(self):
        values = np.arange(100 * 3, dtype=np.float32).reshape(100, 3)
        ds = ForecastWindowDataset(values, 10, 5, 10, 60)
        self.assertEqual(len(ds), 46)
        x, y = ds[0]
        self.assertEqual(tuple(x.shape), (10, 3))
        self.assertEqual(tuple(y.shape), (5, 3))
        self.assertEqual(float(x[0, 0]), 0.0)
        self.assertEqual(float(y[0, 0]), 30.0)


if __name__ == "__main__":
    unittest.main()
