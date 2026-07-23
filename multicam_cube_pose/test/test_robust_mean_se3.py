# Rules applied: unit tests for robust SE(3) helpers with optional manif dependency.
"""Tests for robust SE(3) fusion helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


def _load_robust_mean_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "robust_mean_se3.py"
    try:
        import manifpy  # noqa: F401
    except ImportError:
        return None

    spec = importlib.util.spec_from_file_location("robust_mean_se3_under_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["robust_mean_se3_under_test"] = module
    spec.loader.exec_module(module)
    return module


class TestRobustMeanHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rms3 = _load_robust_mean_module()

    def test_pose_inverse_roundtrip(self) -> None:
        if self.rms3 is None:
            self.skipTest("manifpy not installed")
        angle_rad = 0.3
        c = float(np.cos(angle_rad))
        s = float(np.sin(angle_rad))
        T = np.eye(4)
        T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        T[:3, 3] = [0.1, -0.2, 0.05]
        T_inv = self.rms3._pose_inv(T)
        np.testing.assert_allclose(T_inv @ T, np.eye(4), atol=1e-10)

    def test_robust_weights(self) -> None:
        if self.rms3 is None:
            self.skipTest("manifpy not installed")
        self.assertAlmostEqual(self.rms3._robust_weight(0.0, "cauchy", 1.0), 1.0)
        self.assertLess(self.rms3._robust_weight(2.0, "cauchy", 1.0), 1.0)
        self.assertEqual(self.rms3._robust_weight(0.5, "huber", 1.0), 1.0)
        self.assertAlmostEqual(self.rms3._robust_weight(2.0, "huber", 1.0), 0.5)
        self.assertEqual(self.rms3._robust_weight(2.0, "tukey", 1.0), 0.0)

    def test_mean_of_identical_poses(self) -> None:
        if self.rms3 is None:
            self.skipTest("manifpy not installed")
        T = np.eye(4)
        T[:3, 3] = [0.2, 0.0, -0.1]
        result = self.rms3.robust_riemannian_mean_se3([T, T, T])
        mean, info = result
        np.testing.assert_allclose(mean, T, atol=1e-8)
        self.assertTrue(info.converged)


if __name__ == "__main__":
    unittest.main()
