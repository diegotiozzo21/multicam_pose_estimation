#!/usr/bin/env python3
"""Calibrazione estrinseca multi-camera con cubo ArUco.

L'algoritmo integra: (1) detection ArUco e stima ``T_cam←cube``; (2) lettura campioni da disco
o acquisizione live (``acquire_live_samples``); (3) filtro retroproiezione; (4) fusione estrinseci GTSAM
(``compute_final_extrinsics``) e YAML.
"""

from __future__ import annotations

import datetime
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rospy
import tf.transformations as tft
import yaml
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Pose, PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import Image

try:
    import rospkg
except ImportError:
    rospkg = None

try:
    import gtsam
except ImportError:
    gtsam = None  # type: ignore

# --- costanti nodo ---
SAMPLE_INTERVAL_SEC = 0.35
SYNC_SLOP_SEC = 0.02
ACCURATE_MIN_MARKERS = 2
FAST_MIN_MARKERS = 1
CALIB_FRONTAL_FILTER = True
CALIB_MIN_FRONT_COS = 0.65
CALIB_MIN_AREA_PX2 = 320.0
MAX_SAMPLE_REPROJ_RMS_PX = 2.0
ACQUISITION_TARGET_SAMPLES = 100
MIN_CALIBRATION_SAMPLES = 50


# --- cubo ArUco: detection + posa (ex cube_pose_core, ridotto) ---

def _T_rt(rvec, tvec) -> np.ndarray:
    """Converte rotazione Rodrigues + traslazione in matrice omogenea SE(3).

    Usata per passare dalle uscite OpenCV (``solvePnP``, ``estimatePoseSingleMarkers``)
    a matrici 4x4 coerenti con il resto della pipeline.

    Args:
        rvec: vettore rotazione (3,) o (3,1), formato OpenCV.
        tvec: traslazione (3,) o (3,1) in metri.

    Returns:
        ``numpy.ndarray`` (4, 4) ``float64``, ultima riga ``[0,0,0,1]``.
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).flatten()[:3]
    return T


def plot_camera_frames_T_world_cam(
    T_map: Dict[str, np.ndarray],
    cameras: Sequence[str],
    ref_camera: str,
    *,
    axis_length_m: float = 0.05,
    title: str = "Calibration: camera frames (world)",
) -> None:
    """Mostra origini e assi x,y,z (RGB) di ogni ``T_world_cam``; blocca fino alla chiusura finestra.

    Alla chiusura della figura: ``rospy.signal_shutdown`` e ``sys.exit(0)``.
    """
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError as ex:
        rospy.logwarn("matplotlib non disponibile, salto plot 3D: %s", ex)
        return

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    colors_xyz = ("#d62728", "#2ca02c", "#1f77b4")  # R,G,B ≈ x,y,z

    all_pts: List[np.ndarray] = []
    for cam in cameras:
        T = np.asarray(T_map[cam], dtype=np.float64)
        R = T[:3, :3]
        o = T[:3, 3].reshape(3)
        lbl = "%s (ref)" % cam if cam == ref_camera else cam
        ax.scatter([o[0]], [o[1]], [o[2]], s=36, label=lbl, depthshade=True)
        for j in range(3):
            end = o + float(axis_length_m) * R[:, j]
            all_pts.extend([o, end])
            ax.plot(
                [o[0], end[0]],
                [o[1], end[1]],
                [o[2], end[2]],
                color=colors_xyz[j],
                linewidth=2.0,
                alpha=0.9,
            )

    if all_pts:
        P = np.vstack(all_pts)
        lo = P.min(axis=0)
        hi = P.max(axis=0)
        pad = max(float(axis_length_m) * 2.0, 0.01)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_zlim(lo[2] - pad, hi[2] + pad)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

    ax.set_xlabel("X world [m]")
    ax.set_ylabel("Y world [m]")
    ax.set_zlabel("Z world [m]")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, ncol=1)

    def _on_close(_evt: Any) -> None:
        try:
            rospy.signal_shutdown("3d plot window closed")
        except Exception:
            pass
        plt.close("all")
        sys.exit(0)

    fig.canvas.mpl_connect("close_event", _on_close)
    fig.tight_layout()
    plt.show(block=True)


def matrix_to_flat(T: np.ndarray) -> List[float]:
    """Serializza una trasformazione 4x4 per YAML (ordine row-major).

    Args:
        T: matrice (4, 4) omogenea.

    Returns:
        Lista di 16 float arrotondati a 10 decimali, compatibile con ``T_world_cam`` in uscita.
    """
    return [round(float(v), 10) for v in np.asarray(T, dtype=np.float64).flatten()]


def _T_marker_in_cube(h: float) -> Dict[int, np.ndarray]:
    """Geometria fissa del cubo: trasformazioni ``T_cube←marker`` per facce 10–15.

    Ogni faccia ha un ID ArUco noto; ``h`` è il semi-lato del cubo in metri (``cube_size/2``).

    Args:
        h: semi-lato cubo [m].

    Returns:
        Dizionario ``{face_id: T (4,4)}`` in coordinate cubo (origine al centro).
    """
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
    """Crea un oggetto OpenCV ``DetectorParameters`` compatibile con la versione installata.

    Returns:
        Istanza ``cv2.aruco.DetectorParameters`` (API nuova) o equivalente legacy.
    """
    return cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, "DetectorParameters") else cv2.aruco.DetectorParameters_create()


def default_aruco_detector_params() -> Any:
    """Parametri ArUco di base orientati alla precisione (subpixel, soglie adattive).

    I valori possono essere sovrascritti da ``apply_aruco_detector_rosparams`` / YAML ROS.

    Returns:
        ``DetectorParameters`` con default interni (non legge rospy).
    """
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
        ap.useAruco3Detection = False
    return ap


def apply_aruco_detector_rosparams(ap: Any, get_param: Any) -> Any:
    """Applica i parametri privati ROS ``~aruco_*`` a un ``DetectorParameters`` già creato.

    Consente di allineare detection e raffinamento corner a ``cube_pose_detection_params.yaml``
    senza ricompilare il codice.

    Args:
        ap: oggetto ``cv2.aruco.DetectorParameters`` da modificare in-place.
        get_param: callable tipo ``rospy.get_param`` per leggere chiavi ``~aruco_*``.

    Returns:
        Lo stesso oggetto ``ap`` aggiornato.
    """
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
    if hasattr(ap, "useAruco3Detection"):
        ap.useAruco3Detection = bool(get_param("~aruco_use_aruco3_detection", ap.useAruco3Detection))
    return ap


def _detect_markers(gray: np.ndarray, aruco_dict: Any, aruco_params: Any):
    """Esegue ``detectMarkers`` su immagine in scala di grigi.

    Usa ``ArucoDetector`` se disponibile (OpenCV 4.7+), altrimenti l'API classica.

    Args:
        gray: immagine (H, W) ``uint8`` in grayscale.
        aruco_dict: dizionario ArUco predefinito OpenCV.
        aruco_params: ``DetectorParameters``.

    Returns:
        Tuple ``(corners, ids, rejected)`` come da OpenCV ``detectMarkers``.
    """
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(aruco_dict, aruco_params).detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)


def average_se3_approx(T_list: Sequence[np.ndarray]) -> np.ndarray:
    """Media approssimata su SE(3): baricentro delle traslazioni + quaternione medio (allineato segno).

    Usata per fondere più stime ``T_cam←cube`` o più ``T_ref←cam`` da campioni.

    Args:
        T_list: sequenza di matrici (4, 4) omogenee ``float64``.

    Returns:
        Matrice (4, 4) media.

    Raises:
        ValueError: se ``T_list`` è vuota.
    """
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
    """Coordinate 3D dei 4 vertici del marker nel suo sistema (piano z=0).

    Args:
        sz: lato del marker in metri.

    Returns:
        Array (4, 3) vertici nel frame marker.
    """
    h = float(sz) / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)


def _front_cos(T_cm: np.ndarray) -> float:
    """Prossimità del marker alla vista frontale: ``|R[2,2]|`` su ``T_cam←marker``.

    Valori alti ≈ normale del marker allineata all'asse ottico della camera.

    Args:
        T_cm: matrice (4, 4) ``T_cam←marker``.

    Returns:
        Scalare in [0, 1] circa (modulo della componente usata).
    """
    return float(abs(np.asarray(T_cm, dtype=np.float64)[:3, :3][2, 2]))


def _quad_area_px2(c4: np.ndarray) -> float:
    """Area in pixel² del quadrilatero dato dai 4 corner del marker in immagine.

    Args:
        c4: 4 punti (u, v) in pixel, shape (4, 2) o compatibile.

    Returns:
        Area geometrica del poligono convesso.
    """
    c = np.asarray(c4, dtype=np.float64).reshape(4, 2)
    x, y = c[:, 0], c[:, 1]
    return float(0.5 * abs(
        x[0] * y[1] + x[1] * y[2] + x[2] * y[3] + x[3] * y[0]
        - y[0] * x[1] - y[1] * x[2] - y[2] * x[3] - y[3] * x[0]))


def _gather_obj_img(corners, ids, T_cube_m: Dict[int, np.ndarray], marker_size: float):
    """Costruisce coppie 3D–2D per PnP: punti cubo (frame cubo) vs pixel rilevati.

    Per ogni marker usato, proietta i 4 vertici del quadrato marker nel frame cubo tramite
    ``T_cube←marker`` e abbina i corner immagine.

    Args:
        corners: lista di array corner da ``detectMarkers``.
        ids: array ID marker allineato a ``corners``.
        T_cube_m: mappa ``face_id -> T_cube←marker``.
        marker_size: lato marker [m].

    Returns:
        ``(obj_xyz, img_uv)`` con shape OpenCV per ``solvePnP``, oppure ``(None, None)`` se troppo pochi punti.
    """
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
    """RMS errore di retroproiezione in pixel tra punti 3D e osservazioni 2D.

    Args:
        obj_xyz, img_uv: punti oggetto e immagine (formato come restituito da ``_gather_obj_img``).
        rvec, tvec: pose camera rispetto ai punti oggetto (frame solvePnP).
        K, D: matrice intrinseca e distorsione.

    Returns:
        RMS della distanza euclidea in pixel sul piano immagine.
    """
    proj, _ = cv2.projectPoints(obj_xyz.reshape(-1, 1, 3), rvec, tvec, K, D)
    err = np.linalg.norm(proj.reshape(-1, 2) - img_uv.reshape(-1, 2), axis=1)
    return float(np.sqrt(np.mean(err * err)))


def _refine_joint_pnp(T0, corners, ids, K, D, T_cube_m, marker_size):
    """Raffinamento congiunto della pose cubo: ``solvePnP`` + ``solvePnPRefineLM`` su tutti i corner.

    Args:
        T0: stima iniziale ``T_cam←cube`` (4, 4).
        corners, ids: output detection limitati ai marker usati.
        K, D: intrinseci.
        T_cube_m: geometria ``T_cube←marker``.
        marker_size: lato marker [m].

    Returns:
        ``(T_cam_cube (4,4), rms_px)`` oppure ``(None, None)`` se PnP fallisce.
    """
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
    """Calcola RMS di reproiezione per una pose cubo già nota (senza nuovo solvePnP).

    Args:
        T_cam_cube: matrice (4, 4) ``T_cam←cube``.
        corners, ids, K, D, T_cube_m, marker_size: come in ``_refine_joint_pnp``.

    Returns:
        RMS in pixel, oppure ``None`` se mancano corrispondenze.
    """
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
    """Stima la pose del cubo di calibrazione: ``T_cam←cube`` (4x4).

    Pipeline: grayscale → ``detectMarkers`` → ``estimatePoseSingleMarkers`` per faccia →
    media SE(3) iniziale sui marker selezionati → opzionale PnP+LM su tutti i corner →
    ``reproj_rms_px`` in meta.

    Args:
        img_bgr: frame BGR (H, W, 3).
        K, D: intrinseci camera (``K`` 3x3, ``D`` vettore distorsione).
        cube_size: spigolo cubo [m].
        marker_size: lato stampato del marker ArUco [m].
        face_ids: ID marker ammessi (faccie del cubo, es. 10–15).
        aruco_dict: dizionario OpenCV; default DICT_4X4_50 se ``None``.
        aruco_params: ``DetectorParameters``; default interno se ``None``.
        min_markers: numero minimo di marker facciali richiesti dopo i filtri.
        refine_joint_lm: se True, esegue PnP globale + Levenberg–Marquardt.
        return_meta: se True restituisce ``(T, meta_dict)``, altrimenti solo ``T``.
        kwargs: opzioni calibrazione, es. ``calib_frontal_filter``, ``calib_min_marker_frontality_cos``,
            ``calib_min_marker_area_px2``, ``calib_pick_best_marker_subset``,
            ``calib_single_best_marker_only``.

    Returns:
        Se ``return_meta`` è False: ``numpy.ndarray (4,4)`` oppure ``None``.
        Se True: ``(T, meta)`` con ``meta`` che include almeno ``reproj_rms_px``, ``n_markers``,
        ``refined_pnp``, statistiche di frontality/area; ``(None, None)`` se fallisce.
    """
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


# --- nodo calibrazione ---

def aruco_dictionary(dict_name: str) -> Any:
    """Restituisce il dizionario ArUco predefinito OpenCV dal nome (es. ``DICT_4X4_50``).

    Args:
        dict_name: stringa nome costante OpenCV, con o senza prefisso ``DICT_``.

    Returns:
        Oggetto dizionario ArUco compatibile con ``detectMarkers`` / ``ArucoDetector``.
    """
    key = str(dict_name).strip().upper()
    if not key.startswith("DICT_"):
        key = "DICT_" + key
    dconst = getattr(cv2.aruco, key)
    return cv2.aruco.getPredefinedDictionary(dconst) if hasattr(cv2.aruco, "getPredefinedDictionary") else cv2.aruco.Dictionary_get(dconst)


def camera_id_from_name(camera_name: str) -> int:
    """Estrae l'indice da un nome ``camera_N`` per ``camera_intrinsic_N.yaml`` (robot reale).

    Args:
        camera_name: es. ``camera_2``.

    Returns:
        Intero ``N``.

    Raises:
        ValueError: se il nome non è in forma ``camera_<cifre>``.
    """
    m = re.fullmatch(r"camera_(\d+)", str(camera_name).strip())
    if not m:
        raise ValueError(
            "Impossibile estrarre camera id da %r (atteso nome tipo camera_0 per intrinseci USB)"
            % camera_name
        )
    return int(m.group(1))


def _sort_camera_keys(keys: Sequence[Any]) -> List[Any]:
    """Ordina chiavi camere privilegiando indici numerici (0,1,2,...) poi lessicografico."""
    def _k(v: Any) -> Tuple[int, int, str]:
        s = str(v)
        try:
            return (0, int(s), s)
        except Exception:
            return (1, 0, s)

    return sorted(list(keys), key=_k)


def load_camera_names_from_devices_yaml(path: str) -> List[str]:
    """Estrae nomi ROS camera (`camera_N`) da `camera_devices.yaml`.

    Supporta struttura con `cameras` come mapping (`0: {...}`) o lista.
    Preferisce `camera_ns` (es. `/camera_0`), fallback a `camera_<idx>`.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    cameras = data.get("cameras", {})
    names: List[str] = []
    seen = set()

    def _add(name: str) -> None:
        n = str(name).strip().lstrip("/")
        if not n or n in seen:
            return
        seen.add(n)
        names.append(n)

    if isinstance(cameras, dict):
        for key in _sort_camera_keys(cameras.keys()):
            entry = cameras.get(key, {}) or {}
            ns = str(entry.get("camera_ns", "")).strip()
            if ns:
                n = ns.lstrip("/")
                _add(n.split("/")[0])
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
                n = ns.lstrip("/")
                _add(n.split("/")[0])
            else:
                _add("camera_%d" % idx)

    return names


def default_aruco_params_compat() -> Any:
    """Costruisce i parametri ArUco del nodo: default accurati + override da parametri ROS.

    Returns:
        ``DetectorParameters`` dopo ``default_aruco_detector_params`` e ``apply_aruco_detector_rosparams(rospy.get_param)``.
    """
    ap = default_aruco_detector_params()
    return apply_aruco_detector_rosparams(ap, rospy.get_param)


# --- GTSAM multi-camera extrinsics (stesso schema di ``extrinsic_calibration_gtsam_ros.py``) ---


def _gtsam_obj_key(t: int) -> int:
    return 10_000 + int(t)


def _gtsam_extrinsic_key(cam_idx: int) -> int:
    """Chiave fattore per ``T_ref←cam`` (cam_idx != ref); indice camera come in ``self.cameras``."""
    return 500 + int(cam_idx)


def T_np_to_gtsam_pose3(T: np.ndarray) -> Any:
    """``SE(3)`` 4x4 numpy → ``gtsam.Pose3``."""
    if gtsam is None:
        raise RuntimeError("gtsam non installato")
    T = np.asarray(T, dtype=np.float64)
    Rm = T[:3, :3]
    t = T[:3, 3].flatten()
    return gtsam.Pose3(gtsam.Rot3(Rm), t)


def gtsam_pose3_to_T_np(P: Any) -> np.ndarray:
    """``gtsam.Pose3`` → matrice omogenea 4x4 ``float64``."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(P.rotation().matrix(), dtype=np.float64)
    tr = P.translation()
    # Python gtsam may return translation as ndarray instead of Point3 with .x(), .y(), .z().
    arr = np.asarray(tr, dtype=np.float64).reshape(-1)
    if arr.size >= 3:
        T[:3, 3] = arr[:3]
    else:
        T[:3, 3] = np.array([tr.x(), tr.y(), tr.z()], dtype=np.float64)
    return T


def _gtsam_build_initial_values(
    samples: List[Dict[int, Any]], ref_idx: int, n_cams: int
) -> Any:
    """Inizializzazione euristica: oggetto dalla ref se disponibile; ``T_ref_ci`` dalla prima co-osservazione."""
    values = gtsam.Values()
    for t, obs in enumerate(samples):
        if ref_idx in obs:
            values.insert(_gtsam_obj_key(t), obs[ref_idx])
        else:
            values.insert(_gtsam_obj_key(t), gtsam.Pose3())
    for i in range(n_cams):
        if i == ref_idx:
            continue
        init: Optional[Any] = None
        for _t, obs in enumerate(samples):
            if ref_idx in obs and i in obs:
                T_ref_o = obs[ref_idx]
                T_ci_o = obs[i]
                init = T_ref_o.compose(T_ci_o.inverse())
                break
        if init is None:
            rospy.logwarn(
                "GTSAM init: nessuna co-osservazione ref+cam[%d]; uso identità.", i
            )
            init = gtsam.Pose3()
        values.insert(_gtsam_extrinsic_key(i), init)
    return values


def _gtsam_optimize_extrinsics(
    samples: List[Dict[int, Any]],
    ref_idx: int,
    n_cams: int,
    rot_sigma: float,
    trans_sigma: float,
    huber_k: float,
) -> Tuple[Any, Any]:
    """Ottimizza ``T_ref_o(t)`` e ``T_ref_ci``; la ref è identità implicita (solo misure unary su oggetto)."""
    graph = gtsam.NonlinearFactorGraph()
    sigmas = np.array(
        [rot_sigma, rot_sigma, rot_sigma, trans_sigma, trans_sigma, trans_sigma],
        dtype=float,
    )
    base_noise = gtsam.noiseModel.Diagonal.Sigmas(sigmas)
    robust = gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(huber_k), base_noise
    )

    init = _gtsam_build_initial_values(samples, ref_idx, n_cams)

    if samples:
        prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6) * 1e3)
        T0 = init.atPose3(_gtsam_obj_key(0))
        graph.add(gtsam.PriorFactorPose3(_gtsam_obj_key(0), T0, prior_noise))

    for t, obs in enumerate(samples):
        for cam_idx, z in obs.items():
            if cam_idx == ref_idx:
                # PriorFactorPose3: stesso ruolo del CustomFactor unary (attrarre T_ref_o verso la misura z),
                # con Jacobiani nativi (CustomFactor + H numerico falliva con buffer H vuoti (0,0) in alcune build).
                noise0 = gtsam.noiseModel.Diagonal.Sigmas(sigmas)
                graph.add(gtsam.PriorFactorPose3(_gtsam_obj_key(t), z, noise0))
            else:
                # BetweenFactorPose3(key_cam, key_obj, z): impone inv(T_ref_ci)*T_ref_o = z (T_ci_o).
                # Jacobiani analitici (evita CustomFactor + buffer H vuoti nelle build Python).
                graph.add(
                    gtsam.BetweenFactorPose3(
                        _gtsam_extrinsic_key(cam_idx),
                        _gtsam_obj_key(t),
                        z,
                        robust,
                    )
                )

    params = gtsam.LevenbergMarquardtParams()
    try:
        params.setVerbosityLM("TERMINATION")
    except Exception:  # noqa: BLE001
        pass
    opt = gtsam.LevenbergMarquardtOptimizer(graph, init, params)
    result = opt.optimize()
    return result, graph


class SimpleExtrinsicCalibrator:
    """Nodo ROS: campioni da dataset o acquisizione live, stima ``T_world←cam``, export YAML."""

    def __init__(self) -> None:
        """Inizializza parametri da ROS/private e YAML cubo, carica intrinseci e dizionario ArUco.

        Legge ``~config`` (cubo, elenco camere, ref), soglie acquisizione/calibrazione, filtro reproj.

        Side effects:
            Registra il nodo ``extrinsic_calibrator``, log di configurazione.
        """
        rospy.init_node("extrinsic_calibrator")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.last_sample_t = 0.0
        self.done = False
        self.live_samples: List[Dict[str, np.ndarray]] = []

        self.config_path = str(rospy.get_param("~config", self.default_config_path())).strip()
        self.output_path = str(rospy.get_param("~output", self.default_output_path())).strip()
        self.input_mode = str(rospy.get_param("~extrinsic_input_mode", "live")).strip().lower()
        self.dataset_dir = str(rospy.get_param("~extrinsic_dataset_dir", "")).strip()
        self.collect_duration = float(rospy.get_param("~collect_duration", 120.0))
        self.sync_slop = float(rospy.get_param("~sync_slop", SYNC_SLOP_SEC))
        self.sample_interval = float(rospy.get_param("~sample_interval", SAMPLE_INTERVAL_SEC))
        self.require_nonref_quick = bool(rospy.get_param("~acquisition_require_nonref_quick", False))
        self.acc_min_markers = int(rospy.get_param("~accurate_min_markers", ACCURATE_MIN_MARKERS))
        self.fast_min_markers = int(rospy.get_param("~fast_min_markers", FAST_MIN_MARKERS))
        self.calib_frontal_filter = bool(rospy.get_param("~calib_require_frontal_markers", CALIB_FRONTAL_FILTER))
        self.calib_min_frontality_cos = float(rospy.get_param("~calib_min_marker_frontality_cos", CALIB_MIN_FRONT_COS))
        self.calib_min_area_px2 = float(rospy.get_param("~calib_min_marker_area_px2", CALIB_MIN_AREA_PX2))
        self.max_sample_reproj_px = float(rospy.get_param("~max_sample_reproj_rms_px", MAX_SAMPLE_REPROJ_RMS_PX))

        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cube = cfg["calibration_cube"]
        self.cube_size = float(cube["cube_size"])
        self.marker_size = float(cube["marker_size"])
        self.face_ids = set(cube["face_ids"])
        self.ref_camera = str(cfg.get("reference_camera", "")).strip()
        cfg_cameras = cfg.get("cameras", [])
        self.cameras = list(cfg_cameras) if isinstance(cfg_cameras, list) else []

        devices_yaml = str(
            rospy.get_param("~camera_devices_yaml", self.default_camera_devices_yaml_path())
        ).strip()
        if devices_yaml and os.path.exists(devices_yaml):
            try:
                cameras_from_devices = load_camera_names_from_devices_yaml(devices_yaml)
                if cameras_from_devices:
                    self.cameras = cameras_from_devices
                    rospy.loginfo(
                        "Camera list da camera_devices.yaml (%s): %s",
                        devices_yaml,
                        self.cameras,
                    )
            except Exception as ex:
                rospy.logwarn("Impossibile leggere camera list da %s: %s", devices_yaml, ex)
        elif devices_yaml:
            rospy.logwarn("camera_devices_yaml non trovato: %s (uso config estrinseca)", devices_yaml)

        if not self.cameras:
            raise ValueError("Nessuna camera configurata: impostare cameras nel config o camera_devices.yaml")
        # Policy reale: usa sempre la prima camera della lista (tipicamente camera_0) come riferimento.
        self.ref_camera = self.cameras[0]
        self.acquisition_target_samples = int(rospy.get_param(
            "~acquisition_target_samples", int(cfg.get("acquisition_target_samples", ACQUISITION_TARGET_SAMPLES))))
        self.min_calibration_samples = int(rospy.get_param(
            "~min_calibration_samples",
            int(cfg.get("min_calibration_samples", cfg.get("min_samples_per_camera", MIN_CALIBRATION_SAMPLES)))))
        if self.ref_camera not in self.cameras:
            raise ValueError("reference_camera non presente in cameras")
        self.non_ref_cameras = [c for c in self.cameras if c != self.ref_camera]
        self.fast_pair_counts = {c: 0 for c in self.cameras}
        self._sync_callbacks = 0
        self._reject_no_nonref = 0

        self.aruco_dict = aruco_dictionary(cube.get("marker_dict", "DICT_4X4_50"))
        self.aruco_params = default_aruco_params_compat()
        self.intrinsics = {cam: self.load_intrinsics(cam) for cam in self.cameras}

        self.publish_cube_poses = bool(rospy.get_param("~publish_cube_poses", True))
        self.cube_pose_frame_id = str(rospy.get_param("~cube_pose_frame_id", "")).strip()
        self._cube_pose_pubs: Dict[str, Any] = {}
        if self.publish_cube_poses:
            for cam in self.cameras:
                safe = re.sub(r"[^a-zA-Z0-9_]", "_", cam)
                self._cube_pose_pubs[cam] = rospy.Publisher(
                    "~cube_pose/%s" % safe, PoseStamped, queue_size=32, latch=False
                )
            rospy.loginfo(
                "Pubblicazione pose cubo: ~cube_pose/<camera> (PoseStamped T_cam<-cube), stesso stamp per sample"
            )

        rospy.loginfo("extrinsic_calibrator | ref=%s cameras=%s", self.ref_camera, self.cameras)
        rospy.loginfo(
            "acq_target=%d min_cal=%d reproj<=%.3f",
            self.acquisition_target_samples, self.min_calibration_samples, self.max_sample_reproj_px,
        )
        if not self.dataset_dir:
            rospy.logwarn("~extrinsic_dataset_dir vuoto: nessun JPEG su disco.")
        else:
            rospy.loginfo("dataset_dir=%s", self.dataset_dir)

    def _pose_kw(self, precise: bool) -> Dict[str, Any]:
        """Keyword arguments per ``estimate_cube_pose``: stretti (frontal, single best) solo se ``precise``.

        Args:
            precise: True per calcolo accurato post-acquisizione; False per gate veloce in live.

        Returns:
            Dizionario kwargs (vuoto se non ``precise``).
        """
        if not precise:
            return {}
        return {
            "calib_frontal_filter": self.calib_frontal_filter,
            "calib_min_marker_frontality_cos": self.calib_min_frontality_cos,
            "calib_min_marker_area_px2": self.calib_min_area_px2,
            "calib_pick_best_marker_subset": True,
            "calib_single_best_marker_only": True,
        }

    @staticmethod
    def default_config_path() -> str:
        """Path assoluto al YAML cubo nel package ``multicam_calibration``."""
        if rospkg is not None:
            return os.path.join(rospkg.RosPack().get_path("multicam_calibration"), "config", "extrinsic_cube_calibration.yaml")
        return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "extrinsic_cube_calibration.yaml"))

    @staticmethod
    def default_output_path() -> str:
        """Path assoluto di default per ``camera_extrinsics.yaml`` in ``multicam_calibration``.

        Returns:
            Path file di output estrinseci.
        """
        if rospkg is not None:
            return os.path.join(rospkg.RosPack().get_path("multicam_calibration"), "config", "camera_extrinsics.yaml")
        return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "camera_extrinsics.yaml"))

    @staticmethod
    def default_camera_devices_yaml_path() -> str:
        """Path al mapping USB ``camera_devices.yaml`` (profilo ``real``)."""
        if rospkg is not None:
            return os.path.join(rospkg.RosPack().get_path("multicam_cameras"), "config", "camera_devices.yaml")
        return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "multicam_cameras", "config", "camera_devices.yaml"))

    @staticmethod
    def default_intrinsic_path(camera_id: int) -> str:
        """Path al file intrinseco ``camera_intrinsic_<id>.yaml`` nel package ``multicam_cameras``.

        Args:
            camera_id: indice numerico della camera (es. ``2`` per ``camera_2``).

        Returns:
            Stringa path assoluto o path workspace di fallback.
        """
        if rospkg is not None:
            return os.path.join(rospkg.RosPack().get_path("multicam_cameras"), "config", "camera_intrinsic_%d.yaml" % int(camera_id))
        return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "multicam_cameras", "config", "camera_intrinsic_%d.yaml" % int(camera_id)))

    def load_intrinsics(self, camera_name: str) -> Dict[str, np.ndarray]:
        """Carica ``K`` e ``D`` da ``camera_intrinsic_<N>.yaml`` per ``camera_N``."""
        path = self.default_intrinsic_path(camera_id_from_name(camera_name))
        with open(path, "r", encoding="utf-8") as f:
            y = yaml.safe_load(f)
        return {
            "K": np.array(y["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3),
            "D": np.array(y["distortion_coefficients"]["data"], dtype=np.float64).flatten(),
        }

    def _estimate(self, img: np.ndarray, cam: str, *, fast: bool) -> Any:
        """Chiama ``estimate_cube_pose`` in modalità veloce (acquisizione) o precisa (calibrazione).

        In modalità non veloce, ritenta con ``min_markers`` ridotto se la prima stima fallisce.

        Args:
            img: BGR ``uint8``.
            cam: nome camera in ``self.cameras``.
            fast: True → pochi marker, no LM, no filtri frontal/single-best; False → LM + kwargs precisi.

        Returns:
            ``(T_cam_cube, meta)`` come ``estimate_cube_pose(..., return_meta=True)``.
        """
        intr = self.intrinsics[cam]
        kw = self._pose_kw(precise=not fast)
        if fast:
            return estimate_cube_pose(
                img, intr["K"], intr["D"], self.cube_size, self.marker_size, self.face_ids,
                aruco_dict=self.aruco_dict, aruco_params=self.aruco_params,
                min_markers=self.fast_min_markers, refine_joint_lm=False, return_meta=True, **kw,
            )
        T, meta = estimate_cube_pose(
            img, intr["K"], intr["D"], self.cube_size, self.marker_size, self.face_ids,
            aruco_dict=self.aruco_dict, aruco_params=self.aruco_params,
            min_markers=self.acc_min_markers, refine_joint_lm=True, return_meta=True, **kw,
        )
        if T is not None:
            return T, meta
        return estimate_cube_pose(
            img, intr["K"], intr["D"], self.cube_size, self.marker_size, self.face_ids,
            aruco_dict=self.aruco_dict, aruco_params=self.aruco_params,
            min_markers=self.fast_min_markers, refine_joint_lm=True, return_meta=True, **kw,
        )

    def quick_detect(self, img_bgr: np.ndarray, camera_name: str) -> bool:
        """Gate leggero per acquisizione: verifica se il cubo è rilevabile senza PnP costoso.

        Args:
            img_bgr: frame BGR.
            camera_name: nome camera.

        Returns:
            True se ``estimate_cube_pose`` (fast) restituisce una pose valida.
        """
        T, _ = self._estimate(img_bgr, camera_name, fast=True)
        return T is not None

    def accurate_detect(self, img_bgr: np.ndarray, camera_name: str) -> Any:
        """Stima precisa ``T_cam←cube`` e meta (reproj) per filtri e calcolo estrinseci.

        Args:
            img_bgr: frame BGR.
            camera_name: nome camera.

        Returns:
            ``(T (4,4), meta dict)`` oppure tuple con ``None`` se fallisce.
        """
        return self._estimate(img_bgr, camera_name, fast=False)

    def save_live_sample_to_disk(self, idx: int, frames: Dict[str, np.ndarray]) -> None:
        """Salva un campione sincronizzato come ``sample_XXXXXX/<camera>.jpg`` se ``dataset_dir`` è impostato.

        Args:
            idx: indice 1-based del campione (lunghezza lista dopo append).
            frames: mappa ``camera_name -> immagine BGR``.
        """
        if not self.dataset_dir:
            return
        sample_dir = os.path.join(self.dataset_dir, "sample_%06d" % int(idx))
        os.makedirs(sample_dir, exist_ok=True)
        for cam, img in frames.items():
            cv2.imwrite(os.path.join(sample_dir, "%s.jpg" % cam), img)

    def sync_cb(self, *msgs: Image) -> None:
        """Callback del sincronizzatore: un messaggio ``Image`` per camera, stesso timestamp approssimato.

        Applica intervallo minimo tra sample, ``quick_detect`` su tutte le camere (nessun gate sulla sola ref),
        opzionale ``~acquisition_require_nonref_quick`` sulle sole non-ref, append a ``live_samples``, ecc.

        Args:
            *msgs: tuple di ``sensor_msgs/Image`` nello stesso ordine di ``self.cameras``.
        """
        self._sync_callbacks += 1
        with self.lock:
            if self.done:
                return
        now = time.time()
        if now - self.last_sample_t < self.sample_interval:
            return
        frames: Dict[str, np.ndarray] = {}
        for cam, msg in zip(self.cameras, msgs):
            try:
                frames[cam] = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except CvBridgeError:
                return
        quick_ok: Dict[str, bool] = {}
        for cam in self.cameras:
            quick_ok[cam] = self.quick_detect(frames[cam], cam)
            if quick_ok[cam]:
                self.fast_pair_counts[cam] += 1
        valid_any = sum(1 for v in quick_ok.values() if v)
        if valid_any == 0:
            return
        valid_nonref = sum(1 for cam in self.non_ref_cameras if quick_ok.get(cam, False))
        if self.require_nonref_quick and valid_nonref == 0:
            self._reject_no_nonref += 1
            return
        with self.lock:
            self.live_samples.append(frames)
            self.last_sample_t = now
            idx = len(self.live_samples)
        self.save_live_sample_to_disk(idx, frames)
        rospy.loginfo("Sample live %d (quick ok=%d, non-ref quick=%d)", idx, valid_any, valid_nonref)
        if idx >= self.acquisition_target_samples:
            with self.lock:
                self.done = True
            rospy.loginfo("Target acquisizione %d raggiunto.", self.acquisition_target_samples)

    def acquire_live_samples(self) -> List[Dict[str, np.ndarray]]:
        """Sottoscrive ``/<camera>/image_raw``, attende fino a target sample o timeout ``collect_duration``.

        Returns:
            Copia della lista di dict ``camera -> ndarray BGR`` acquisiti.
        """
        if self.dataset_dir:
            os.makedirs(self.dataset_dir, exist_ok=True)
        subs = [Subscriber("/%s/image_raw" % cam, Image) for cam in self.cameras]
        sync = ApproximateTimeSynchronizer(subs, queue_size=20, slop=self.sync_slop)
        sync.registerCallback(self.sync_cb)
        t0 = time.time()
        while not rospy.is_shutdown():
            with self.lock:
                if self.done:
                    break
            if time.time() - t0 >= self.collect_duration:
                rospy.loginfo("Timeout acquisizione.")
                break
            rospy.sleep(0.1)
        for s in subs:
            s.unregister()
        rospy.loginfo("Live: sync_cb=%d sample=%d", self._sync_callbacks, len(self.live_samples))
        with self.lock:
            return list(self.live_samples)

    def load_frame_samples(self) -> List[Dict[str, np.ndarray]]:
        """Modalità ``frames``: legge sottocartelle ``sample_*`` sotto ``extrinsic_dataset_dir``.

        Returns:
            Lista di dict ``camera -> immagine``, solo entry con ref e almeno una non-ref presenti.

        Raises:
            ValueError: se directory dataset assente o non valida.
        """
        if not self.dataset_dir or not os.path.isdir(self.dataset_dir):
            raise ValueError("extrinsic_dataset_dir mancante o non valida.")
        out: List[Dict[str, np.ndarray]] = []
        for d in sorted(
            x for x in os.listdir(self.dataset_dir)
            if x.startswith("sample_") and os.path.isdir(os.path.join(self.dataset_dir, x))
        ):
            root = os.path.join(self.dataset_dir, d)
            frames: Dict[str, np.ndarray] = {}
            for cam in self.cameras:
                candidates = [
                    os.path.join(root, "%s.jpg" % cam),
                    os.path.join(root, "%s.jpeg" % cam),
                    os.path.join(root, "%s.png" % cam),
                ]
                if is_usb_style_camera_name(cam):
                    idx = camera_id_from_name(cam)
                    candidates.extend(
                        [
                            os.path.join(root, "camera_%d.jpg" % idx),
                            os.path.join(root, "camera_%d.png" % idx),
                        ]
                    )
                p = next((q for q in candidates if os.path.isfile(q)), None)
                if p is None:
                    continue
                im = cv2.imread(p, cv2.IMREAD_COLOR)
                if im is not None:
                    frames[cam] = im
            if self.ref_camera in frames and any(c in frames for c in self.non_ref_cameras):
                out.append(frames)
        rospy.loginfo("Frames caricati: %d", len(out))
        return out

    @staticmethod
    def _meta_reproj_rms_px(meta: Dict[str, Any]) -> float:
        """Estrae ``reproj_rms_px`` dal meta oppure ``inf`` se mancante (sample da scartare dal filtro).

        Args:
            meta: dizionario restituito da ``accurate_detect`` / ``estimate_cube_pose``.

        Returns:
            Scalare float pixel RMS, o ``inf``.
        """
        v = meta.get("reproj_rms_px")
        return float("inf") if v is None else float(v)

    @staticmethod
    def _T_cam_cube_to_geometry_pose(T: np.ndarray) -> Pose:
        """Converte ``T_cam←cube`` (4x4) in ``geometry_msgs/Pose`` (origine cubo nel frame camera)."""
        T = np.asarray(T, dtype=np.float64)
        q = tft.quaternion_from_matrix(T)
        p = Pose()
        p.position.x = float(T[0, 3])
        p.position.y = float(T[1, 3])
        p.position.z = float(T[2, 3])
        p.orientation.x = float(q[0])
        p.orientation.y = float(q[1])
        p.orientation.z = float(q[2])
        p.orientation.w = float(q[3])
        return p

    def _publish_cube_pose_stamped(self, cam: str, T_cam_cube: np.ndarray, stamp: rospy.Time, sample_index: int) -> None:
        """Pubblica ``PoseStamped`` per una camera: pose del cubo rispetto al frame della camera.

        Args:
            cam: nome camera (chiave publisher).
            T_cam_cube: matrice 4x4 ``T_cam←cube``.
            stamp: timestamp ROS condiviso tra tutte le camere dello stesso sample.
            sample_index: indice del sample nella lista (``header.seq``).
        """
        if not self.publish_cube_poses or cam not in self._cube_pose_pubs:
            return
        fid = self.cube_pose_frame_id if self.cube_pose_frame_id else "%s_optical_frame" % cam
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = fid
        msg.header.seq = int(sample_index)
        msg.pose = self._T_cam_cube_to_geometry_pose(T_cam_cube)
        self._cube_pose_pubs[cam].publish(msg)

    def build_transform_lists(
        self, samples: List[Dict[str, np.ndarray]]
    ) -> Tuple[Dict[str, List[Optional[np.ndarray]]], Dict[str, Any]]:
        """Per ogni indice di campione e ogni camera produce un elemento allineato: ``T_cam←cube`` o ``None``.

        Tutte le liste ``per_cam[cam]`` hanno lunghezza ``len(samples)``; l'elemento ``k`` corrisponde
        allo stesso sample per tutte le camere. ``None`` indica frame assente, detection fallita o reproj
        oltre soglia. Se ``~max_sample_reproj_rms_px`` ≤ 0 il filtro reproj è disattivato.

        Non si calcola ``T_ref←cam``: ogni trasformata è nel frame della rispettiva camera.

        Se ``~publish_cube_poses`` è true, pubblica solo quando la pose è valida (non ``None``).

        Args:
            samples: lista di frame sincronizzati (come da live o da disco).

        Returns:
            Tuple ``(per_cam, stats)`` con ``per_cam[cam][k]`` in ``{ ndarray (4,4), None }``,
            e ``stats`` con ``n_samples``, ``max_rms_px``, ``skipped_reproj_per_cam``.
        """
        per_cam: Dict[str, List[Optional[np.ndarray]]] = {c: [] for c in self.cameras}
        skip_reproj: Dict[str, int] = {c: 0 for c in self.cameras}
        max_px = self.max_sample_reproj_px
        for sample_index, frames in enumerate(samples):
            pub_stamp = rospy.Time.now()
            for cam in self.cameras:
                img = frames.get(cam)
                if img is None:
                    per_cam[cam].append(None)
                    continue
                T_cam_cube, meta_cam = self.accurate_detect(img, cam)
                if T_cam_cube is None or meta_cam is None:
                    per_cam[cam].append(None)
                    continue
                if max_px > 0.0 and self._meta_reproj_rms_px(meta_cam) > max_px:
                    skip_reproj[cam] += 1
                    per_cam[cam].append(None)
                    continue
                per_cam[cam].append(T_cam_cube)
                if self.publish_cube_poses:
                    self._publish_cube_pose_stamped(cam, T_cam_cube, pub_stamp, sample_index)
        stats = {
            "n_samples": len(samples),
            "max_rms_px": float(max_px),
            "skipped_reproj_per_cam": dict(skip_reproj),
        }
        rospy.loginfo("reproj filter: skipped_reproj_per_cam=%s", skip_reproj)
        return per_cam, stats

    def compute_final_extrinsics(self, per_cam: Dict[str, List[Optional[np.ndarray]]]) -> Dict[str, np.ndarray]:
        """Ottimizza in GTSAM (come ``extrinsic_calibration_gtsam_ros.py``) le estrinseche ``T_world←cam``.

        Mondo = frame della camera di riferimento (``self.ref_camera``): ``T_world_ref = I``.
        Per ogni altro ``cam`` stima ``T_ref_cam`` con fattori su misure ``T_cam←cube`` allineate nel tempo.

        Args:
            per_cam: ``camera -> [T_cam_cube | None, ...]`` (stesso indice = stesso sample).

        Returns:
            ``T_map[camera]`` = ``T_world_cam`` (4,4).

        Raises:
            RuntimeError: se ``gtsam`` manca, nessun sample, o ottimizzazione senza osservazioni.
        """
        if gtsam is None:
            raise RuntimeError(
                "Il pacchetto Python gtsam non è disponibile. Installare gtsam nel container/ambiente ROS."
            )
        n_cams = len(self.cameras)
        if n_cams < 2:
            raise RuntimeError("Servono almeno 2 camere per la calibrazione estrinseca GTSAM.")
        ref_idx = self.cameras.index(self.ref_camera)
        n_t = len(per_cam[self.cameras[0]])
        if not all(len(per_cam[c]) == n_t for c in self.cameras):
            raise RuntimeError("Liste per_cam non allineate (lunghezze diverse).")
        samples: List[Dict[int, Any]] = []
        for t in range(n_t):
            obs: Dict[int, Any] = {}
            for i, cam in enumerate(self.cameras):
                M = per_cam[cam][t]
                if M is not None:
                    obs[i] = T_np_to_gtsam_pose3(M)
            if obs:
                samples.append(obs)
        if not samples:
            raise RuntimeError("Nessuna osservazione valida per GTSAM (tutte None).")

        rot_sigma = float(rospy.get_param("~gtsam_rot_sigma_rad", 0.02))
        trans_sigma = float(rospy.get_param("~gtsam_trans_sigma_m", 0.01))
        huber_k = float(rospy.get_param("~gtsam_huber_k", 1.345))

        try:
            result, _graph = _gtsam_optimize_extrinsics(
                samples, ref_idx, n_cams, rot_sigma, trans_sigma, huber_k
            )
        except Exception as ex:  # noqa: BLE001
            rospy.logerr("GTSAM optimize failed: %s", ex)
            raise RuntimeError("GTSAM optimization failed: %s" % ex) from ex

        T_map: Dict[str, np.ndarray] = {}
        for i, cam in enumerate(self.cameras):
            if i == ref_idx:
                T_map[cam] = np.eye(4, dtype=np.float64)
            else:
                P = result.atPose3(_gtsam_extrinsic_key(i))
                T_map[cam] = gtsam_pose3_to_T_np(P)
                rospy.loginfo("GTSAM %s T_world_cam (ref=%s)", cam, self.ref_camera)
        return T_map

    def write_yaml(
        self, T_map: Dict[str, np.ndarray], validation: Dict[str, Dict[str, Any]], reproj_filter: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Scrive il file YAML estrinseci (``T_world_cam`` flat) e metadati run.

        Args:
            T_map: trasformate finali per ogni camera.
            validation: metriche opzionali per chiave ``validation`` nel YAML (può essere ``{}``).
            reproj_filter: statistiche filtro reproj (opzionale).

        Side effects:
            Crea directory padre se necessario; scrive ``self.output_path``.
        """
        doc: Dict[str, Any] = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "reference_frame": self.ref_camera,
            "reference_camera": self.ref_camera,
            "anchored_to_marker": False,
            "input_mode": self.input_mode,
            "min_calibration_samples": self.min_calibration_samples,
            "acquisition_target_samples": self.acquisition_target_samples,
            "cameras": {cam: {"T_world_cam": matrix_to_flat(T_map[cam])} for cam in self.cameras},
            "validation": validation,
        }
        if reproj_filter:
            doc["reproj_filter"] = reproj_filter
        os.makedirs(os.path.dirname(self.output_path) or ".", exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False, allow_unicode=True)
        rospy.loginfo("YAML: %s", self.output_path)

    def run(self) -> None:
        """Esegue pipeline: campioni (``frames`` o ``live``) → ``build_transform_lists`` → ``compute_final_extrinsics`` → YAML.

        Raises:
            RuntimeError: se non ci sono sample acquisiti o GTSAM fallisce.
        """
        samples = self.load_frame_samples() if self.input_mode == "frames" else self.acquire_live_samples()
        if not samples:
            raise RuntimeError("Nessun sample.")
        rospy.loginfo("Sample totali: %d", len(samples))
        per_cam, rfst = self.build_transform_lists(samples)
        T_map = self.compute_final_extrinsics(per_cam)
        self.write_yaml(T_map, {}, reproj_filter=rfst)
        rospy.loginfo("Completato.")
        if rospy.get_param("~plot_camera_frames", True):
            plot_camera_frames_T_world_cam(
                T_map,
                self.cameras,
                self.ref_camera,
                axis_length_m=float(rospy.get_param("~plot_axis_length_m", 0.05)),
            )


if __name__ == "__main__":
    try:
        SimpleExtrinsicCalibrator().run()
    except rospy.ROSInterruptException:
        pass
    except Exception as ex:
        rospy.logfatal("Extrinsic calibrator failed: %s", ex)
        raise
