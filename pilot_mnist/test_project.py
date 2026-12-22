"""Small deterministic checks for the experiment, without downloads."""

import unittest

import numpy as np
import torch

import run
from residual import residual


class ExperimentTests(unittest.TestCase):
    def test_equal_exposure(self):
        for name in ("fade", "reverse", "fixed", "early", "late"):
            counts = run.exposures(name)
            self.assertEqual(len(counts), 7)
            self.assertEqual(sum(counts), 28000)
        np.testing.assert_array_equal(
            run.exposures("fade")[::-1], run.exposures("reverse")
        )
        self.assertEqual(run.exposures("early")[-1], 4000)
        self.assertEqual(run.exposures("late")[-1], 4000)
        self.assertEqual(run.exposures("early")[:6][::-1], run.exposures("late")[:6])

    def test_patch_only_changes_margin(self):
        x = torch.zeros(10, 3, 14, 18, device=run.device)
        for size in range(1, 5):
            z = run.stamp(x, torch.arange(10, device=run.device), size)
            self.assertEqual(torch.count_nonzero(x).item(), 0)
            torch.testing.assert_close(z[:, :, 0, -1], run.palette)
            self.assertEqual(z[:, :, :, :14].count_nonzero().item(), 0)
            self.assertEqual(z.any(dim=1).sum().item(), 10 * size**2)
        self.assertEqual(run.palette.unique(dim=0).shape[0], 10)

    def test_classifiers(self):
        for net in (run.model("cnn"), run.model("mlp"), residual("res")):
            logits = net(torch.ones(2, 3, 14, 18))
            self.assertEqual(logits.shape, (2, 10))
            torch.nn.functional.cross_entropy(logits, torch.tensor([1, 3])).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))


if __name__ == "__main__":
    unittest.main()
