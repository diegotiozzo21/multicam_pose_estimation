# Rules applied: unit tests for cube face transforms without requiring a live ROS master.
"""Tests for ArUco cube face geometry helpers used by pose estimation."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np


def _load_visualize_cube_module():
    """Load visualize_cube.py with lightweight stubs for ROS-only imports."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "visualize_cube.py"

    stubs = {
        "cv2": types.ModuleType("cv2"),
        "yaml": types.ModuleType("yaml"),
        "rospy": types.SimpleNamespace(get_param=lambda *a, **k: None, loginfo=lambda *a, **k: None),
        "tf": types.ModuleType("tf"),
        "tf.transformations": types.ModuleType("tf.transformations"),
        "tf2_ros": types.ModuleType("tf2_ros"),
        "cv_bridge": types.ModuleType("cv_bridge"),
        "geometry_msgs": types.ModuleType("geometry_msgs"),
        "geometry_msgs.msg": types.ModuleType("geometry_msgs.msg"),
        "sensor_msgs": types.ModuleType("sensor_msgs"),
        "sensor_msgs.msg": types.ModuleType("sensor_msgs.msg"),
        "visualization_msgs": types.ModuleType("visualization_msgs"),
        "visualization_msgs.msg": types.ModuleType("visualization_msgs.msg"),
        "message_filters": types.ModuleType("message_filters"),
        "rospkg": None,
    }
    stubs["yaml"].safe_load = lambda *a, **k: {}
    stubs["cv2"].aruco = types.SimpleNamespace(
        DetectorParameters=object,
        DetectorParameters_create=lambda: object,
        CORNER_REFINE_SUBPIX=0,
        CORNER_REFINE_NONE=1,
        CORNER_REFINE_APRILTAG=2,
        ArucoDetector=object,
        detectMarkers=lambda *a, **k: None,
    )
    stubs["cv2"].Rodrigues = lambda *a, **k: (np.eye(3), None)
    # Provide attributes expected at import time.
    stubs["geometry_msgs.msg"].Pose = object
    stubs["geometry_msgs.msg"].PoseWithCovarianceStamped = object
    stubs["sensor_msgs.msg"].Image = object
    stubs["visualization_msgs.msg"].Marker = object
    stubs["visualization_msgs.msg"].MarkerArray = object
    stubs["message_filters"].ApproximateTimeSynchronizer = object
    stubs["message_filters"].Subscriber = object
    stubs["cv_bridge"].CvBridge = object
    stubs["cv_bridge"].CvBridgeError = Exception
    stubs["tf.transformations"].quaternion_from_matrix = lambda T: np.array([0.0, 0.0, 0.0, 1.0])
    stubs["tf.transformations"].quaternion_matrix = lambda q: np.eye(4)
    stubs["tf"].transformations = stubs["tf.transformations"]

    saved = {}
    for name, module in stubs.items():
        saved[name] = sys.modules.get(name)
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module

    # Stub robust_mean_se3 dependency imported by visualize_cube.
    rms3 = types.ModuleType("robust_mean_se3")
    sys.modules["robust_mean_se3"] = rms3

    try:
        spec = importlib.util.spec_from_file_location("visualize_cube_under_test", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
        sys.modules.pop("robust_mean_se3", None)
        sys.modules.pop("visualize_cube_under_test", None)


class TestCubeFaceTransforms(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vc = _load_visualize_cube_module()

    def test_marker_face_centers_lie_on_cube_faces(self) -> None:
        half_edge_m = 0.015
        T_marker_in_cube = self.vc._T_marker_in_cube(half_edge_m)
        self.assertEqual(sorted(T_marker_in_cube.keys()), [10, 11, 12, 13, 14, 15])

        expected_centers = {
            10: np.array([half_edge_m, 0.0, 0.0]),
            11: np.array([-half_edge_m, 0.0, 0.0]),
            12: np.array([0.0, half_edge_m, 0.0]),
            13: np.array([0.0, -half_edge_m, 0.0]),
            14: np.array([0.0, 0.0, half_edge_m]),
            15: np.array([0.0, 0.0, -half_edge_m]),
        }
        for face_id, T in T_marker_in_cube.items():
            self.assertEqual(T.shape, (4, 4))
            self.assertTrue(np.allclose(T[3], [0.0, 0.0, 0.0, 1.0]))
            R = T[:3, :3]
            self.assertTrue(np.allclose(R @ R.T, np.eye(3), atol=1e-9))
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
            np.testing.assert_allclose(T[:3, 3], expected_centers[face_id], atol=1e-12)

    def test_camera_name_parsing(self) -> None:
        path = self.vc._intrinsic_yaml_path("camera_3")
        self.assertTrue(path.endswith("camera_intrinsic_3.yaml"))
        with self.assertRaises(ValueError):
            self.vc._intrinsic_yaml_path("front_cam")

    def test_average_se3_single_pose_is_identity_preserving(self) -> None:
        T = np.eye(4)
        T[:3, 3] = [0.1, -0.2, 0.3]
        out = self.vc.average_se3_approx([T])
        np.testing.assert_allclose(out, T)


class TestConfigValidation(unittest.TestCase):
    def test_cube_geometry_yaml_has_required_keys(self) -> None:
        path = (
            Path(__file__).resolve().parents[2]
            / "multicam_calibration"
            / "config"
            / "extrinsic_cube_calibration.yaml"
        )
        text = path.read_text(encoding="utf-8")
        self.assertIn("calibration_cube:", text)
        self.assertIn("cube_size:", text)
        self.assertIn("marker_size:", text)
        self.assertIn("face_ids:", text)
        self.assertIn("marker_dict:", text)

    def test_camera_devices_example_is_consistent(self) -> None:
        path = (
            Path(__file__).resolve().parents[2]
            / "multicam_cameras"
            / "config"
            / "camera_devices.yaml"
        )
        text = path.read_text(encoding="utf-8")
        self.assertIn("num_cameras:", text)
        self.assertIn("cameras:", text)
        self.assertIn("camera_ns:", text)
        self.assertIn("frame_id:", text)


if __name__ == "__main__":
    unittest.main()
