#!/usr/bin/env python3
"""RViz visualization of ArUco cube pose: multi-camera sync, PnP, fused mean vs per-camera views.

Subscribes to ``/<camera>/image_raw`` for every camera in the devices YAML, synchronizes frames,
estimates ``T_cam←cube`` with the same pipeline as ``extrinsic_calibrator_gtsam``, transforms into
``~fixed_frame`` using TF2 only (does not read ``camera_extrinsics.yaml``; use
``publish_extrinsic_camera_tf.py``), and publishes ``visualization_msgs/MarkerArray``:
fused cube (opaque green) and one cube per camera (distinct color, slight alpha/scale offset).

Also publishes ``geometry_msgs/PoseWithCovarianceStamped`` on ``~pose_with_covariance``
(frame ``~fixed_frame``): robust Riemannian SE(3) mean and 6x6 tangent covariance
(row-major, ROS message order).

Optional: ``~log_aruco_detections`` and ``~log_aruco_detections_period`` log per-camera marker
and reprojection diagnostics.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import rospy
import tf.transformations as tft
import tf2_ros
import yaml
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Pose, PoseWithCovarianceStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray

try:
    import rospkg
except ImportError:
    rospkg = None

# Stesso package degli script installati in bin
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import robust_mean_se3 as rms3  # noqa: E402


def default_config_path() -> str:
    if rospkg is not None:
        return os.path.join(rospkg.RosPack().get_path("multicam_calibration"), "config", "extrinsic_cube_calibration.yaml")
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "multicam_calibration", "config", "extrinsic_cube_calibration.yaml"))


def default_intrinsic_path(camera_id: int) -> str:
    if rospkg is not None:
        return os.path.join(rospkg.RosPack().get_path("multicam_cameras"), "config", "camera_intrinsic_%d.yaml" % int(camera_id))
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "multicam_cameras", "config", "camera_intrinsic_%d.yaml" % int(camera_id)))


def _intrinsic_yaml_path(camera_name: str) -> str:
    m = re.search(r"(\d+)$", str(camera_name))
    if not m:
        raise ValueError("Expected camera name like camera_N, got: %r" % camera_name)
    return default_intrinsic_path(int(m.group(1)))


def _T_rt(rvec, tvec) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).flatten()[:3]
    return T


def _transform_stamped_to_matrix(ts: Any) -> np.ndarray:
    q = ts.transform.rotation
    t = ts.transform.translation
    T = tft.quaternion_matrix([q.x, q.y, q.z, q.w])
    T[0, 3] = t.x
    T[1, 3] = t.y
    T[2, 3] = t.z
    return T


def _pose_error_se3(T_nom: np.ndarray, T_cal: np.ndarray) -> Tuple[float, float]:
    E = np.linalg.inv(np.asarray(T_nom, dtype=np.float64)) @ np.asarray(T_cal, dtype=np.float64)
    dt = float(np.linalg.norm(E[:3, 3]))
    R = E[:3, :3]
    tr = float(np.trace(R))
    c = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    dr = float(np.degrees(np.arccos(c)))
    return dt, dr


def _T_marker_in_cube(h: float) -> Dict[int, np.ndarray]:
    h = float(h)
    return {
        10: np.array([[0, 0, 1, h], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64),
        11: np.array([[0, 0, -1, -h], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64),
        12: np.array([[-1, 0, 0, 0], [0, 0, 1, h], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64),
        13: np.array([[1, 0, 0, 0], [0, 0, -1, -h], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64),
        14: np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, h], [0, 0, 0, 1]], dtype=np.float64),
        15: np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -h], [0, 0, 0, 1]], dtype=np.float64),
    }


def _detector_params_new() -> Any:
    if hasattr(cv2.aruco, "DetectorParameters"):
        return cv2.aruco.DetectorParameters()
    return cv2.aruco.DetectorParameters_create()


def default_aruco_detector_params() -> Any:
    ap = _detector_params_new()
    ap.minMarkerPerimeterRate = 0.01
    ap.adaptiveThreshWinSizeMin, ap.adaptiveThreshWinSizeMax, ap.adaptiveThreshWinSizeStep = 3, 41, 2
    ap.adaptiveThreshConstant = 5
    ap.minDistanceToBorder = 2
    ap.perspectiveRemovePixelPerCell = 5
    ap.perspectiveRemoveIgnoredMarginPerCell = 0.15
    ap.maxErroneousBitsInBorderRate = 0.45
    ap.errorCorrectionRate = 0.6
    ap.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    ap.cornerRefinementWinSize, ap.cornerRefinementMaxIterations, ap.cornerRefinementMinAccuracy = 11, 120, 0.005
    for attr, val in (
        ("polygonalApproxAccuracyRate", 0.025),
        ("minMarkerDistanceRate", 0.04),
        ("minOtsuStdDev", 8.0),
    ):
        if hasattr(ap, attr):
            setattr(ap, attr, val)
    if hasattr(ap, "useAruco3Detection"):
        ap.useAruco3Detection = True
    return ap


def apply_aruco_detector_rosparams(ap: Any, get_param: Any) -> Any:
    refine_subpix = bool(get_param("~aruco_corner_refine_subpix", True))
    rm = str(get_param("~aruco_corner_refine_method", "")).strip().lower()
    if rm:
        if rm in ("none", "off", "disabled"):
            ap.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        elif rm in ("subpix", "subpixel"):
            ap.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        elif rm == "apriltag":
            ap.cornerRefinementMethod = (
                cv2.aruco.CORNER_REFINE_APRILTAG if hasattr(cv2.aruco, "CORNER_REFINE_APRILTAG") else cv2.aruco.CORNER_REFINE_SUBPIX
            )
        else:
            ap.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    elif not refine_subpix:
        ap.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    ap.cornerRefinementWinSize = int(get_param("~aruco_corner_refine_win_size", ap.cornerRefinementWinSize))
    ap.cornerRefinementMaxIterations = int(get_param("~aruco_corner_refine_max_iter", ap.cornerRefinementMaxIterations))
    ap.cornerRefinementMinAccuracy = float(get_param("~aruco_corner_refine_min_accuracy", ap.cornerRefinementMinAccuracy))
    ap.minMarkerPerimeterRate = float(get_param("~aruco_min_marker_perimeter_rate", ap.minMarkerPerimeterRate))
    ap.adaptiveThreshWinSizeMin = int(get_param("~aruco_adaptive_thresh_win_size_min", ap.adaptiveThreshWinSizeMin))
    ap.adaptiveThreshWinSizeMax = int(get_param("~aruco_adaptive_thresh_win_size_max", ap.adaptiveThreshWinSizeMax))
    ap.adaptiveThreshWinSizeStep = int(get_param("~aruco_adaptive_thresh_win_size_step", ap.adaptiveThreshWinSizeStep))
    ap.adaptiveThreshConstant = int(get_param("~aruco_adaptive_thresh_constant", ap.adaptiveThreshConstant))
    ap.minDistanceToBorder = int(get_param("~aruco_min_distance_to_border", ap.minDistanceToBorder))
    ap.perspectiveRemovePixelPerCell = int(get_param("~aruco_perspective_remove_pixel_per_cell", ap.perspectiveRemovePixelPerCell))
    ap.perspectiveRemoveIgnoredMarginPerCell = float(
        get_param("~aruco_perspective_remove_ignored_margin_per_cell", ap.perspectiveRemoveIgnoredMarginPerCell))
    ap.maxErroneousBitsInBorderRate = float(get_param("~aruco_max_erroneous_bits_in_border_rate", ap.maxErroneousBitsInBorderRate))
    ap.errorCorrectionRate = float(get_param("~aruco_error_correction_rate", ap.errorCorrectionRate))
    return ap


def default_aruco_params_compat() -> Any:
    ap = default_aruco_detector_params()
    return apply_aruco_detector_rosparams(ap, rospy.get_param)


def _detect_markers(gray: np.ndarray, aruco_dict: Any, aruco_params: Any):
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(aruco_dict, aruco_params).detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)


def average_se3_approx(T_list: Sequence[np.ndarray]) -> np.ndarray:
    if not T_list:
        raise ValueError("average_se3_approx: empty")
    if len(T_list) == 1:
        return np.asarray(T_list[0], dtype=np.float64).copy()
    mean_pos = np.mean([T[:3, 3] for T in T_list], axis=0)
    quats = np.array([tft.quaternion_from_matrix(T) for T in T_list], dtype=np.float64)
    dots = np.einsum("j,ij->i", quats[0], quats)
    for i in range(len(quats)):
        if dots[i] < 0:
            quats[i] = -quats[i]
    mean_q = quats.mean(axis=0)
    nq = np.linalg.norm(mean_q)
    mean_q = quats[0] if nq < 1e-12 else mean_q / nq
    T_avg = tft.quaternion_matrix(mean_q)
    T_avg[:3, 3] = mean_pos
    return T_avg.astype(np.float64)


def _corners_marker_plane(sz: float) -> np.ndarray:
    h = float(sz) / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)


def _front_cos(T_cm: np.ndarray) -> float:
    return float(abs(np.asarray(T_cm, dtype=np.float64)[:3, :3][2, 2]))


def _quad_area_px2(c4: np.ndarray) -> float:
    c = np.asarray(c4, dtype=np.float64).reshape(4, 2)
    x, y = c[:, 0], c[:, 1]
    return float(0.5 * abs(
        x[0] * y[1] + x[1] * y[2] + x[2] * y[3] + x[3] * y[0]
        - y[0] * x[1] - y[1] * x[2] - y[2] * x[3] - y[3] * x[0]))


def _gather_obj_img(corners, ids, T_cube_m: Dict[int, np.ndarray], marker_size: float):
    cm = _corners_marker_plane(marker_size)
    obj, img = [], []
    for i, mid in enumerate(ids.flatten()):
        mid = int(mid)
        Tcm = T_cube_m.get(mid)
        if Tcm is None:
            continue
        pts = corners[i].reshape(4, 2)
        for j in range(4):
            obj.append((Tcm @ np.append(cm[j], 1.0))[:3])
            img.append(pts[j])
    if len(obj) < 4:
        return None, None
    return (
        np.array(obj, dtype=np.float64).reshape(-1, 1, 3),
        np.array(img, dtype=np.float64).reshape(-1, 1, 2),
    )


def _rms_reproj(obj_xyz, img_uv, rvec, tvec, K, D) -> float:
    proj, _ = cv2.projectPoints(obj_xyz.reshape(-1, 1, 3), rvec, tvec, K, D)
    err = np.linalg.norm(proj.reshape(-1, 2) - img_uv.reshape(-1, 2), axis=1)
    return float(np.sqrt(np.mean(err * err)))


def _refine_joint_pnp(T0, corners, ids, K, D, T_cube_m, marker_size):
    obj, uv = _gather_obj_img(corners, ids, T_cube_m, marker_size)
    if obj is None:
        return None, None
    r0, _ = cv2.Rodrigues(T0[:3, :3])
    t0 = T0[:3, 3].reshape(3, 1).astype(np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, uv, K, D, r0, t0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None, None
    except cv2.error:
        return None, None
    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj, uv, K, D, rvec, tvec)
    except cv2.error:
        pass
    return _T_rt(rvec, tvec), _rms_reproj(obj, uv, rvec, tvec, K, D)


def _rms_init_pose(T_cam_cube, corners, ids, K, D, T_cube_m, marker_size):
    obj, uv = _gather_obj_img(corners, ids, T_cube_m, marker_size)
    if obj is None:
        return None
    rvec, _ = cv2.Rodrigues(T_cam_cube[:3, :3].astype(np.float64))
    tvec = T_cam_cube[:3, 3].reshape(3, 1)
    return _rms_reproj(obj, uv, rvec, tvec, K, D)


def estimate_cube_pose(
    img_bgr: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    cube_size: float,
    marker_size: float,
    face_ids: Any,
    aruco_dict=None,
    aruco_params=None,
    min_markers: int = 1,
    refine_joint_lm: bool = True,
    return_meta: bool = False,
    **kwargs: Any,
) -> Any:
    if aruco_dict is None:
        aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
    if aruco_params is None:
        aruco_params = default_aruco_detector_params()
    ff = bool(kwargs.get("calib_frontal_filter", False))
    fcos = float(kwargs.get("calib_min_marker_frontality_cos", 0.0))
    amin = float(kwargs.get("calib_min_marker_area_px2", 0.0))
    pick_best = bool(kwargs.get("calib_pick_best_marker_subset", False))
    single_best = bool(kwargs.get("calib_single_best_marker_only", False))
    T_cube_m = _T_marker_in_cube(float(cube_size) / 2.0)
    face_ok = set(face_ids)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _detect_markers(gray, aruco_dict, aruco_params)
    if ids is None:
        return (None, None) if return_meta else None
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, float(marker_size), K, D)
    cand = []
    for i, mid in enumerate(ids.flatten()):
        mid = int(mid)
        if mid not in face_ok or mid not in T_cube_m:
            continue
        Tcm = _T_rt(rvecs[i], tvecs[i])
        Tcc = Tcm @ np.linalg.inv(T_cube_m[mid])
        fr, ar = _front_cos(Tcm), _quad_area_px2(corners[i].reshape(4, 2))
        if ff and ((fcos > 0 and fr < fcos) or (amin > 0 and ar < amin)):
            continue
        cand.append((i, Tcc, fr, ar, fr * max(ar, 1.0)))
    if pick_best and cand:
        cand = sorted(cand, key=lambda x: x[4], reverse=True)
    if single_best and cand:
        cand = [cand[0]]
    if len(cand) < int(min_markers):
        return (None, None) if return_meta else None
    used = [c[0] for c in cand]
    corners_u = [corners[j] for j in used]
    ids_u = ids[np.array(used, dtype=np.int32)]
    T_init = average_se3_approx([c[1] for c in cand])
    meta: Dict[str, Any] = {
        "n_markers": len(cand),
        "reproj_rms_px": None,
        "refined_pnp": False,
        "marker_frontality_min": float(np.min([c[2] for c in cand])) if cand else None,
        "marker_frontality_mean": float(np.mean([c[2] for c in cand])) if cand else None,
        "marker_area_mean_px2": float(np.mean([c[3] for c in cand])) if cand else None,
    }
    T_out = T_init.copy()
    if refine_joint_lm:
        T_lm, rms = _refine_joint_pnp(T_init, corners_u, ids_u, K, D, T_cube_m, float(marker_size))
        if T_lm is not None:
            T_out, meta["reproj_rms_px"], meta["refined_pnp"] = T_lm, rms, True
    if meta["reproj_rms_px"] is None:
        meta["reproj_rms_px"] = _rms_init_pose(T_init, corners_u, ids_u, K, D, T_cube_m, float(marker_size))
    return (T_out, meta) if return_meta else T_out


def aruco_dictionary(dict_name: str) -> Any:
    key = str(dict_name).strip().upper()
    if not key.startswith("DICT_"):
        key = "DICT_" + key
    dconst = getattr(cv2.aruco, key)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(dconst)
    return cv2.aruco.Dictionary_get(dconst)


def _default_camera_devices_yaml_path() -> str:
    if rospkg is not None:
        return os.path.join(rospkg.RosPack().get_path("multicam_cameras"), "config", "camera_devices.yaml")
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "multicam_cameras", "config", "camera_devices.yaml"))


def _sort_camera_keys(keys: List[Any]) -> List[Any]:
    def _k(v: Any) -> Tuple[int, int, str]:
        s = str(v)
        try:
            return (0, int(s), s)
        except Exception:
            return (1, 0, s)

    return sorted(list(keys), key=_k)


def _load_cameras_from_devices_yaml(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    cameras = data.get("cameras", {})
    out: List[str] = []
    seen: Set[str] = set()

    def _add(name: str) -> None:
        n = str(name).strip().lstrip("/")
        if not n or n in seen:
            return
        seen.add(n)
        out.append(n)

    if isinstance(cameras, dict):
        for key in _sort_camera_keys(list(cameras.keys())):
            entry = cameras.get(key, {}) or {}
            ns = str(entry.get("camera_ns", "")).strip()
            if ns:
                _add(ns.lstrip("/").split("/")[0])
                continue
            try:
                _add("camera_%d" % int(key))
            except Exception:
                continue
    elif isinstance(cameras, list):
        for idx, entry in enumerate(cameras):
            entry = entry or {}
            ns = str(entry.get("camera_ns", "")).strip() if isinstance(entry, dict) else ""
            if ns:
                _add(ns.lstrip("/").split("/")[0])
            else:
                _add("camera_%d" % idx)

    return out


def _load_intrinsics_yaml(camera_name: str) -> Dict[str, np.ndarray]:
    path = _intrinsic_yaml_path(camera_name)
    with open(path, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    return {
        "K": np.array(y["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3),
        "D": np.array(y["distortion_coefficients"]["data"], dtype=np.float64).flatten(),
    }


def _init_intrinsics(cameras: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    return {cam: _load_intrinsics_yaml(cam) for cam in cameras}


def _load_cube_config(
    config_path: str,
) -> Tuple[float, float, Set[int], List[str], str]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cube = dict(cfg["calibration_cube"])
    cameras: List[str] = list(cfg.get("cameras", []))

    devices_yaml = str(rospy.get_param("~camera_devices_yaml", _default_camera_devices_yaml_path())).strip()
    if devices_yaml and os.path.exists(devices_yaml):
        try:
            cameras_from_devices = _load_cameras_from_devices_yaml(devices_yaml)
            if cameras_from_devices:
                cameras = cameras_from_devices
                rospy.loginfo("visualize_cube | cameras da camera_devices.yaml: %s", cameras)
        except Exception as ex:
            rospy.logwarn("visualize_cube | errore lettura %s: %s", devices_yaml, ex)
    elif devices_yaml:
        rospy.logwarn("visualize_cube | camera_devices_yaml non trovato: %s", devices_yaml)

    if not cameras:
        raise ValueError("Nessuna camera configurata: definire cameras o camera_devices.yaml")
    marker_dict = str(cube.get("marker_dict", "DICT_4X4_50"))
    return (
        float(cube["cube_size"]),
        float(cube["marker_size"]),
        set(cube["face_ids"]),
        cameras,
        marker_dict,
    )


def _T_to_pose(T: np.ndarray) -> Pose:
    T = np.asarray(T, dtype=np.float64)
    q = tft.quaternion_from_matrix(T)
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(T[0, 3]), float(T[1, 3]), float(T[2, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (
        float(q[0]),
        float(q[1]),
        float(q[2]),
        float(q[3]),
    )
    return p


def _cube_marker(
    frame_id: str,
    stamp: rospy.Time,
    T_world_cube: np.ndarray,
    cube_size: float,
    ns: str,
    mid: int,
    rgba: Tuple[float, float, float, float],
    *,
    scale_mul: float = 1.0,
) -> Marker:
    m = Marker()
    m.header.frame_id = frame_id
    m.header.stamp = stamp
    m.ns = ns
    m.id = int(mid)
    m.type = Marker.CUBE
    m.action = Marker.ADD
    m.pose = _T_to_pose(T_world_cube)
    s = float(cube_size) * float(scale_mul)
    m.scale.x = m.scale.y = m.scale.z = s
    m.color.r, m.color.g, m.color.b, m.color.a = float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])
    m.lifetime = rospy.Duration(0)
    return m


def _rgba_for_camera(cam: str, alpha: float) -> Tuple[float, float, float, float]:
    """Colore stabile per nome camera (RGB distinti; alpha uniforme)."""
    palette = (
        (0.92, 0.28, 0.24),
        (0.20, 0.55, 0.95),
        (0.95, 0.75, 0.15),
        (0.55, 0.25, 0.85),
        (0.15, 0.82, 0.55),
        (0.95, 0.45, 0.12),
        (0.45, 0.82, 0.95),
        (0.85, 0.35, 0.55),
        (0.65, 0.65, 0.35),
        (0.35, 0.35, 0.90),
    )
    i = sum(ord(c) for c in cam) % len(palette)
    r, g, b = palette[i]
    a = max(0.08, min(1.0, float(alpha)))
    return (r, g, b, a)


class VisualizeCubeNode:
    """Nodo ROS: sync immagini, PnP cubo, TF ``fixed_frame``, marker RViz, statistiche deviazioni."""

    def __init__(self) -> None:
        rospy.init_node("visualize_cube", anonymous=False)
        self._bridge = CvBridge()
        # TF only: this node does not load camera_extrinsics.yaml. Publish /tf_static e.g.
        # publish_extrinsic_camera_tf.py; fixed_frame must exist (often camera_0_optical_frame).
        self._fixed_frame = str(rospy.get_param("~fixed_frame", "camera_0_optical_frame")).strip()
        self._tf_timeout = float(rospy.get_param("~tf_lookup_timeout", 1.0))
        self._sync_slop = float(rospy.get_param("~sync_slop", 0.02))
        config_path = str(rospy.get_param("~config", default_config_path())).strip()
        (
            self._cube_size,
            self._marker_size,
            self._face_ids,
            self._cameras,
            marker_dict,
        ) = _load_cube_config(config_path)
        rospy.loginfo(
            "visualize_cube | cube_size=%.5f marker_size=%.5f cameras=%s fixed_frame=%s",
            self._cube_size,
            self._marker_size,
            self._cameras,
            self._fixed_frame,
        )
        self._intrinsics = _init_intrinsics(self._cameras)
        self._aruco_dict = aruco_dictionary(rospy.get_param("~marker_dict", marker_dict))
        self._aruco_params = default_aruco_params_compat()
        # Modalita' permissiva per visualizzazione live: nessun filtro che scarta pose.
        self._min_markers = 1
        self._pose_kw: Dict[str, Any] = {
            "calib_frontal_filter": False,
            "calib_min_marker_frontality_cos": 0.0,
            "calib_min_marker_area_px2": 0.0,
            "calib_pick_best_marker_subset": False,
            "calib_single_best_marker_only": False,
        }
        self._per_cam_alpha = float(rospy.get_param("~per_camera_marker_alpha", 0.55))
        # Leggermente >1 così i cubi per-camera sporgono oltre la media e si vedono anche se quasi allineati.
        self._per_cam_scale = float(rospy.get_param("~per_camera_marker_scale", 1.07))
        self._robust_kernel = str(rospy.get_param("~robust_kernel", "cauchy")).strip().lower()
        self._robust_c = float(rospy.get_param("~robust_c", 2.5))
        self._sigma_t = float(rospy.get_param("~sigma_t", 1.0))
        self._sigma_r = float(rospy.get_param("~sigma_r", 1.0))
        self._cov_eigen_floor = float(rospy.get_param("~covariance_eigenvalue_floor", 1e-12))
        self._mean_init_approx = bool(rospy.get_param("~robust_mean_init_from_approx", True))
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer)
        self._pub = rospy.Publisher("~marker_array", MarkerArray, queue_size=2, latch=False)
        self._pub_pose_cov = rospy.Publisher(
            "~pose_with_covariance", PoseWithCovarianceStamped, queue_size=2, latch=False
        )
        self._cum: Dict[str, Dict[str, float]] = {
            c: {"sum_dt_mm": 0.0, "sum_dr_deg": 0.0, "n": 0.0} for c in self._cameras
        }
        self._batch_idx = 0
        self._published_any_markers = False
        self._cum_global: Dict[str, float] = {"sum_dt_mm": 0.0, "sum_dr_deg": 0.0, "n": 0.0}
        self._cum_mean_batch_pos: Dict[str, float] = {"sum_x_m": 0.0, "sum_y_m": 0.0, "sum_z_m": 0.0, "n": 0.0}
        self._log_aruco = bool(rospy.get_param("~log_aruco_detections", True))
        self._log_aruco_period = float(rospy.get_param("~log_aruco_detections_period", 1.0))
        self._last_aruco_log_t = 0.0
        subs = [Subscriber("/%s/image_raw" % c, Image) for c in self._cameras]
        self._sync = ApproximateTimeSynchronizer(subs, queue_size=12, slop=self._sync_slop)
        self._sync.registerCallback(self._on_sync)
        rospy.loginfo(
            "visualize_cube | sync slop=%.3f s, topic ~marker_array (MarkerArray: 1 mean + 1 per camera), "
            "~pose_with_covariance (robust SE(3) mean + tangent 6x6 covariance)",
            self._sync_slop,
        )
        rospy.loginfo(
            "visualize_cube | ArUco debug: ~log_aruco_detections=%s ~log_aruco_detections_period=%.2f s",
            self._log_aruco,
            self._log_aruco_period,
        )
        rospy.loginfo(
            "visualize_cube | RViz marker cleanup abilitato: vengono pubblicate solo pose correnti "
            "(singole camere + media del batch)."
        )

    def _publish_clear_markers(self, stamp: rospy.Time) -> None:
        ma = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self._fixed_frame
        clear.header.stamp = stamp
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        self._pub.publish(ma)

    def _lookup_T_fixed_optical(self, cam: str, stamp: rospy.Time) -> Optional[np.ndarray]:
        optical = "%s_optical_frame" % cam
        try:
            ts = self._tf_buffer.lookup_transform(
                self._fixed_frame,
                optical,
                stamp,
                rospy.Duration(self._tf_timeout),
            )
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            try:
                ts = self._tf_buffer.lookup_transform(
                    self._fixed_frame,
                    optical,
                    rospy.Time(0),
                    rospy.Duration(self._tf_timeout),
                )
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
                rospy.logwarn_throttle(5.0, "TF %s → %s: %s", self._fixed_frame, optical, e)
                return None
        return _transform_stamped_to_matrix(ts)

    def _robust_mean_kw(self) -> Dict[str, Any]:
        return {
            "kernel": self._robust_kernel,
            "c": self._robust_c,
            "sigma_t": self._sigma_t,
            "sigma_r": self._sigma_r,
        }

    def _on_sync(self, *img_msgs: Image) -> None:
        stamp = img_msgs[0].header.stamp
        T_world: Dict[str, np.ndarray] = {}
        t_now = rospy.get_time()
        do_aruco_log = (
            self._log_aruco
            and self._log_aruco_period > 0.0
            and (t_now - self._last_aruco_log_t) >= self._log_aruco_period
        )
        if do_aruco_log:
            self._last_aruco_log_t = t_now
        aruco_log_parts: List[str] = []
        for cam, msg in zip(self._cameras, img_msgs):
            try:
                bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except CvBridgeError as e:
                rospy.logwarn("CvBridge %s: %s", cam, e)
                continue
            intr = self._intrinsics[cam]
            n_raw = 0
            cube_ids: List[int] = []
            if do_aruco_log:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                _corners, ids, _rej = _detect_markers(gray, self._aruco_dict, self._aruco_params)
                if ids is not None:
                    n_raw = int(ids.size)
                    cube_ids = [int(i) for i in ids.flatten() if int(i) in self._face_ids]
            est = estimate_cube_pose(
                bgr,
                intr["K"],
                intr["D"],
                self._cube_size,
                self._marker_size,
                self._face_ids,
                aruco_dict=self._aruco_dict,
                aruco_params=self._aruco_params,
                min_markers=self._min_markers,
                refine_joint_lm=True,
                return_meta=True,
                **self._pose_kw,
            )
            T_cam_cube, meta = est
            if do_aruco_log:
                pose_ok = T_cam_cube is not None
                n_used = int(meta["n_markers"]) if meta else 0
                reproj = meta.get("reproj_rms_px") if meta else None
                reproj_s = "%.3f" % float(reproj) if reproj is not None else "n/a"
                aruco_log_parts.append(
                    "%s: aruco_raw=%d on_cube_face_ids=%d ids=%s | pose_ok=%s n_pnp=%s reproj_px=%s"
                    % (
                        cam,
                        n_raw,
                        len(cube_ids),
                        str(cube_ids) if cube_ids else "[]",
                        pose_ok,
                        n_used,
                        reproj_s,
                    )
                )
            if T_cam_cube is None:
                rospy.logdebug("visualize_cube | nessuna pose %s meta=%s", cam, meta)
                continue
            T_fix_cam = self._lookup_T_fixed_optical(cam, stamp)
            if T_fix_cam is None:
                if do_aruco_log and aruco_log_parts:
                    aruco_log_parts[-1] += " | TF_FAIL(%s→%s_optical_frame)" % (
                        self._fixed_frame,
                        cam,
                    )
                continue
            T_world[cam] = T_fix_cam @ np.asarray(T_cam_cube, dtype=np.float64)
        if do_aruco_log and aruco_log_parts:
            rospy.loginfo("[visualize_cube] ArUco / pose per camera:\n  " + "\n  ".join(aruco_log_parts))

        if not T_world:
            if self._published_any_markers:
                self._publish_clear_markers(stamp)
                self._published_any_markers = False
            return

        Ts = list(T_world.values())
        kw = self._robust_mean_kw()
        init = average_se3_approx(Ts) if self._mean_init_approx else None
        try:
            T_mean, mean_info = rms3.robust_riemannian_mean_se3(Ts, init_pose=init, **kw)
            if not mean_info.converged:
                rospy.logwarn_throttle(
                    10.0,
                    "visualize_cube | robust Riemannian mean did not converge in %d iters (last ||delta||=%.3e)",
                    mean_info.iterations,
                    mean_info.final_step_norm,
                )
        except Exception as e:
            rospy.logwarn("visualize_cube | robust mean failed (%s), fallback to average_se3_approx", e)
            T_mean = average_se3_approx(Ts)

        try:
            cov6 = rms3.compute_tangent_covariance_at_mean(
                Ts, T_mean, eigenvalue_floor=self._cov_eigen_floor, **kw
            )
        except Exception as e:
            rospy.logwarn_throttle(5.0, "visualize_cube | covariance at mean failed: %s", e)
            cov6 = np.eye(6, dtype=float) * 1e-6

        self._batch_idx += 1

        ma = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self._fixed_frame
        clear.header.stamp = stamp
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        # Prima le singole camere (colori), poi la media sopra: in RViz l’ordine aiuta a non “perdere” i layer.
        a = max(0.08, min(1.0, self._per_cam_alpha))
        for idx, (cam, Twc) in enumerate(sorted(T_world.items()), start=1):
            rgba = _rgba_for_camera(cam, a)
            ma.markers.append(
                _cube_marker(
                    self._fixed_frame,
                    stamp,
                    Twc,
                    self._cube_size,
                    "visualize_cube_cam",
                    idx,
                    rgba,
                    scale_mul=self._per_cam_scale,
                )
            )
        ma.markers.append(
            _cube_marker(
                self._fixed_frame,
                stamp,
                T_mean,
                self._cube_size,
                "visualize_cube_mean",
                0,
                (0.05, 0.95, 0.08, 1.0),
                scale_mul=1.0,
            )
        )
        self._pub.publish(ma)
        self._published_any_markers = True

        pwc = PoseWithCovarianceStamped()
        pwc.header.frame_id = self._fixed_frame
        pwc.header.stamp = stamp
        pwc.pose.pose = _T_to_pose(T_mean)
        pwc.pose.covariance = cov6.astype(np.float64).reshape(36, order="C").tolist()
        self._pub_pose_cov.publish(pwc)

        rospy.logdebug(
            "visualize_cube | batch #%d markers=%d (mean + %d cameras)",
            self._batch_idx,
            len(ma.markers),
            len(T_world),
        )

        batch_parts: List[str] = []
        for cam in sorted(T_world.keys()):
            dt_m, dr_deg = _pose_error_se3(T_mean, T_world[cam])
            dt_mm = dt_m * 1000.0
            batch_parts.append("%s: dpos=%.2f mm drot=%.2f deg" % (cam, dt_mm, dr_deg))
            self._cum[cam]["sum_dt_mm"] += dt_mm
            self._cum[cam]["sum_dr_deg"] += dr_deg
            self._cum[cam]["n"] += 1.0
            self._cum_global["sum_dt_mm"] += dt_mm
            self._cum_global["sum_dr_deg"] += dr_deg
            self._cum_global["n"] += 1.0

        cum_parts: List[str] = []
        for cam in sorted(self._cum.keys()):
            n = self._cum[cam]["n"]
            if n < 1.0:
                continue
            cum_parts.append(
                "%s: mean dpos=%.2f mm mean drot=%.2f deg (n=%d)"
                % (cam, self._cum[cam]["sum_dt_mm"] / n, self._cum[cam]["sum_dr_deg"] / n, int(n))
            )

        self._cum_mean_batch_pos["sum_x_m"] += float(T_mean[0, 3])
        self._cum_mean_batch_pos["sum_y_m"] += float(T_mean[1, 3])
        self._cum_mean_batch_pos["sum_z_m"] += float(T_mean[2, 3])
        self._cum_mean_batch_pos["n"] += 1.0
        n_batch_pos = max(1.0, self._cum_mean_batch_pos["n"])
        cum_x = self._cum_mean_batch_pos["sum_x_m"] / n_batch_pos
        cum_y = self._cum_mean_batch_pos["sum_y_m"] / n_batch_pos
        cum_z = self._cum_mean_batch_pos["sum_z_m"] / n_batch_pos
        n_global = self._cum_global["n"]
        global_s = "n/a"
        if n_global > 0.0:
            global_s = "mean dpos=%.2f mm mean drot=%.2f deg (n=%d)" % (
                self._cum_global["sum_dt_mm"] / n_global,
                self._cum_global["sum_dr_deg"] / n_global,
                int(n_global),
            )

        rospy.loginfo(
            "[visualize_cube] batch #%d | da media batch: %s",
            self._batch_idx,
            " | ".join(batch_parts),
        )
        if cum_parts:
            rospy.loginfo("[visualize_cube] deviazioni medie cumulative vs media di batch: %s", " | ".join(cum_parts))
        rospy.loginfo(
            "[visualize_cube] media cumulativa globale sessione: %s | "
            "mean(batch_mean_pos)=(%.4f, %.4f, %.4f) m (n_batch=%d)",
            global_s,
            cum_x,
            cum_y,
            cum_z,
            int(self._cum_mean_batch_pos["n"]),
        )


def main() -> None:
    try:
        VisualizeCubeNode()
    except rospy.ROSInterruptException:
        return
    rospy.spin()


if __name__ == "__main__":
    main()
