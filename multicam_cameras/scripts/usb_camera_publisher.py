#!/usr/bin/env python3
"""Publish sensor_msgs/Image from a V4L2/USB device (OpenCV).

Remap ``image`` to the full topic (e.g. camera_front/image_raw).

Uses OpenCV VideoCapture CAP_PROP_* on the V4L2 backend (typical UVC path when
vendors say the camera is "OpenCV compatible").

Typical mapping from ``v4l2-ctl -d /dev/videoN --list-ctrls`` (names may vary):

  brightness, contrast, saturation, hue  -> ~brightness, ~contrast, ...
  white_balance_automatic (bool)         -> ~wb_auto (manual|auto)
  white_balance_temperature              -> ~wb_temperature (often inactive until manual WB)
  gamma, sharpness                       -> ~gamma, ~sharpness
  backlight_compensation                 -> ~backlight (CAP_PROP_BACKLIGHT)
  auto_exposure (menu, often 1=Manual, 3=Aperture/auto) -> ~exposure_auto or ~exposure_auto_absolute
  exposure_time_absolute                 -> ~exposure (often inactive until manual auto_exposure)

Controls not exposed by OpenCV here are set via ``v4l2-ctl`` when the device
resolves to ``/dev/video*`` (see ~power_line_frequency, ~exposure_dynamic_framerate).

Params:
  ~device: OpenCV index (default 2), V4L path e.g. /dev/video2, or v4l2 Bus info e.g.
      usb-0000:00:14.0-1.2 (stable per USB port; resolved to /dev/video* at startup).
  ~frame_id: frame_id for Image header (default camera_front_optical_frame)
  ~image_width, ~image_height: 0 = use driver default; else CAP_PROP
  ~fps: loop rate and CAP_PROP_FPS when > 0 (default 30)
  ~fourcc: four chars e.g. MJPG, YUYV — applied before W/H if non-empty
  ~exposure_auto: empty = skip; "auto" | "manual" (tries UVC-style 1/3 then 0.25/0.75)
  ~exposure_auto_absolute: if set, written directly to CAP_PROP_AUTO_EXPOSURE (use value
      from: v4l2-ctl -d /dev/videoN --list-ctrls, e.g. exposure_auto 1=Manual 3=Aperture)
  ~exposure, ~gain, ~brightness, ~contrast, ~saturation, ~hue: applied if param set
  ~wb_auto: empty = skip; "auto" | "manual"
  ~wb_temperature: if param set and driver supports it
  ~sharpness, ~gamma, ~backlight, ~zoom, ~focus, ~iris: if param set
  ~autofocus: if param set (0/1; CAP_PROP_AUTOFOCUS when available)
  ~power_line_frequency: if set, v4l2-ctl --set-ctrl (menu index 0..N-1, often 0=Disabled 1=50Hz 2=60Hz)
  ~exposure_dynamic_framerate: if set (0/1), v4l2-ctl exposure_dynamic_framerate
  ~intrinsics_config: if set, YAML path (see config/camera_intrinsics.yaml); used for
      image_width/height when those params are 0 and to build sensor_msgs/CameraInfo
      on topic ``camera_info`` (for image_proc / rectification).
  ~publish_camera_info: default true; publish CameraInfo when intrinsics load successfully.
  ~log_usb_identity: if true (default), log USB serial / vendor / product after open (see below).
  ~suppress_jpeg_warnings: if true (default), suppress libjpeg stderr warnings from MJPG decode.

  Multi-camera: rosrun multicam_cameras setup_usb_cameras.py (writes Bus info to camera_devices.yaml),
  or list_usb_cameras.py, then roslaunch multicam_cameras usb_cameras.launch.
  When ~camera_devices_yaml is set (non-empty) and ~camera_devices_entry is a non-negative integer,
  the open device is read from that file's ``cameras: {entry}: device``; on failure, ~device is used.

  ~camera_devices_yaml: path to camera_devices.yaml (default unset = use ~device only).
  ~camera_devices_entry: index matching YAML ``cameras:`` keys (0 .. N-1).

USB serial / identity (Linux):
  Many UVC devices expose no unique USB serial; then only idVendor:idProduct and bus
  position are available. When present, we read ``serial`` from the USB device sysfs node
  (parent of the V4L interface), or parse ``udevadm info -q property -n /dev/videoN`` for
  ID_SERIAL_SHORT / ID_SERIAL if udevadm is installed. A stable ``~usb_identity`` string
  is also set on the private namespace for launch files / other nodes.
"""
import contextlib
import importlib.util
import os
import subprocess
import sys

import numpy as np
import cv2
import rospy
import yaml
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo

_v4l2_usb_bus_mod = None


def _get_v4l2_usb_bus():
    """Load multicam_cameras/scripts/v4l2_usb_bus.py (same dir as this node)."""
    global _v4l2_usb_bus_mod
    if _v4l2_usb_bus_mod is not None:
        return _v4l2_usb_bus_mod
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v4l2_usb_bus.py")
    spec = importlib.util.spec_from_file_location("v4l2_usb_bus", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _v4l2_usb_bus_mod = mod
    return mod


def _device_from_camera_devices_yaml(path, entry_id):
    """Return V4L device path from multicam_cameras/config/camera_devices.yaml."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = yaml.safe_load(f)
    if not data or not isinstance(data.get("cameras"), dict):
        raise ValueError("missing or invalid 'cameras' mapping")
    cams = data["cameras"]
    block = cams.get(entry_id)
    if block is None:
        block = cams.get(str(entry_id))
    if not isinstance(block, dict):
        raise ValueError("cameras[%r] not found" % (entry_id,))
    dev = block.get("device")
    if not dev or not isinstance(dev, str):
        raise ValueError("cameras[%r] has no string 'device'" % (entry_id,))
    return dev.strip()


def _open_capture(device):
    """Use V4L2 on Linux so /dev/video* is not handed to GStreamer as a URI."""
    if isinstance(device, str) and device.isdigit():
        device = int(device)
    if isinstance(device, int):
        return cv2.VideoCapture(device, cv2.CAP_V4L2)
    if isinstance(device, str):
        return cv2.VideoCapture(device, cv2.CAP_V4L2)
    return cv2.VideoCapture(device)


@contextlib.contextmanager
def _suppress_native_stderr(enabled):
    """Temporarily silence C/C++ libraries that write directly to stderr."""
    if not enabled:
        yield
        return

    saved_fd = None
    devnull = None
    try:
        saved_fd = os.dup(2)
        devnull = open(os.devnull, "w")
        os.dup2(devnull.fileno(), 2)
    except OSError:
        if saved_fd is not None:
            os.close(saved_fd)
        if devnull is not None:
            devnull.close()
        yield
        return

    try:
        yield
    finally:
        try:
            os.dup2(saved_fd, 2)
        finally:
            os.close(saved_fd)
            devnull.close()


def _try_set(cap, prop_id, value, label):
    """Try cap.set; log result. Many UVC cameras ignore unsupported controls."""
    try:
        ok = cap.set(prop_id, float(value))
    except (TypeError, ValueError):
        rospy.logwarn("Invalid value for %s: %r", label, value)
        return False
    if ok:
        rospy.loginfo("Camera %s = %s", label, value)
    else:
        rospy.logwarn("Camera rejected %s = %s (unsupported?)", label, value)
    return bool(ok)


def _probe_set(cap, prop_id, value):
    """Like set() without logging; for trying multiple UVC conventions."""
    try:
        return bool(cap.set(prop_id, float(value)))
    except (TypeError, ValueError):
        return False


def _apply_fourcc(cap, code):
    code = (code or "").strip().upper()
    if len(code) != 4:
        if code:
            rospy.logwarn("~fourcc must be 4 chars (got %r), skipping", code)
        return
    fourcc = cv2.VideoWriter_fourcc(*code)
    if _try_set(cap, cv2.CAP_PROP_FOURCC, fourcc, "FOURCC(%s)" % code):
        rospy.sleep(0.05)


def _apply_exposure_auto(cap, mode):
    """Try UVC-style integers first (1=Manual, 3=Auto per Linux V4L2), then 0.25/0.75."""
    if rospy.has_param("~exposure_auto_absolute"):
        v = rospy.get_param("~exposure_auto_absolute")
        _try_set(cap, cv2.CAP_PROP_AUTO_EXPOSURE, v, "AUTO_EXPOSURE(exposure_auto_absolute)")
        return

    mode = (mode or "").strip().lower()
    if not mode:
        return
    if mode not in ("manual", "auto"):
        rospy.logwarn("~exposure_auto must be 'auto' or 'manual', got %r", mode)
        return

    prop = cv2.CAP_PROP_AUTO_EXPOSURE
    if mode == "manual":
        candidates = (1.0, 0.25, 0.0)
        tag = "manual"
    else:
        candidates = (3.0, 0.75)
        tag = "auto"

    for v in candidates:
        if _probe_set(cap, prop, v):
            rospy.loginfo("Camera AUTO_EXPOSURE(%s) = %s", tag, v)
            return
    rospy.logwarn(
        "AUTO_EXPOSURE(%s) failed for %s. Use: v4l2-ctl -d /dev/videoN --list-ctrls "
        "then set ~exposure_auto_absolute to the driver's value (often 1=Manual, 3=Auto).",
        tag,
        candidates,
    )


def _apply_wb_auto(cap, mode):
    mode = (mode or "").strip().lower()
    if not mode:
        return
    if mode == "manual":
        _try_set(cap, cv2.CAP_PROP_AUTO_WB, 0, "AUTO_WB(manual)")
    elif mode == "auto":
        _try_set(cap, cv2.CAP_PROP_AUTO_WB, 1, "AUTO_WB(auto)")
    else:
        rospy.logwarn("~wb_auto must be 'auto' or 'manual', got %r", mode)


def _optional_float(cap, param_name, prop_id, label):
    if not rospy.has_param(param_name):
        return
    val = rospy.get_param(param_name)
    _try_set(cap, prop_id, val, label)


def _v4l2_device_path(device):
    """Path for v4l2-ctl, or None if unknown (e.g. non-/dev URI)."""
    if isinstance(device, str) and device.strip().startswith("usb-"):
        try:
            r = _get_v4l2_usb_bus().resolve_bus_to_capture_device(device.strip())
            if r:
                return r
        except Exception:
            pass
        return None
    if isinstance(device, str) and device.startswith("/dev/video"):
        return device
    if isinstance(device, str) and device.isdigit():
        return "/dev/video%s" % device
    if isinstance(device, int):
        return "/dev/video%d" % device
    return None


def _usb_identity_sysfs(video_dev_path):
    """Read USB device attrs by walking up from the V4L interface sysfs node.

    Returns dict with optional keys: serial, manufacturer, product, idVendor,
    idProduct, busnum, devnum (only non-empty values).
    """
    name = os.path.basename(video_dev_path)
    if not name.startswith("video"):
        return {}
    dev_link = os.path.join("/sys/class/video4linux", name, "device")
    if not os.path.isdir(dev_link):
        return {}
    cur = os.path.realpath(dev_link)
    for _ in range(16):
        id_vendor_path = os.path.join(cur, "idVendor")
        if os.path.isfile(id_vendor_path):
            out = {}
            for fn in (
                "serial",
                "manufacturer",
                "product",
                "idVendor",
                "idProduct",
                "busnum",
                "devnum",
            ):
                fp = os.path.join(cur, fn)
                if not os.path.isfile(fp):
                    continue
                try:
                    with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                        v = fh.read().strip()
                    if v:
                        out[fn] = v
                except OSError:
                    pass
            return out
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return {}


def _usb_identity_udev(video_dev_path):
    """Parse udevadm properties if available (ID_SERIAL*, vendor/model)."""
    if not os.path.exists(video_dev_path):
        return {}
    try:
        r = subprocess.run(
            ["udevadm", "info", "-q", "property", "-n", video_dev_path],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
    except FileNotFoundError:
        return {}
    except subprocess.TimeoutExpired:
        return {}
    if r.returncode != 0 or not (r.stdout or "").strip():
        return {}
    keys = (
        "ID_SERIAL_SHORT",
        "ID_SERIAL",
        "ID_VENDOR_ID",
        "ID_MODEL_ID",
        "ID_VENDOR",
        "ID_MODEL",
        "ID_USB_SERIAL_SHORT",
        "ID_USB_SERIAL",
        "ID_PATH",
    )
    out = {}
    for line in r.stdout.splitlines():
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k in keys and v.strip():
            out[k] = v.strip()
    return out


def _v4l_stable_symlinks(video_path):
    """Symlinks under /dev/v4l/by-path and by-id that resolve to the same device."""
    if not video_path or not os.path.exists(video_path):
        return [], []
    want = os.path.realpath(video_path)
    by_path, by_id = [], []
    for sub, bucket in (("by-path", by_path), ("by-id", by_id)):
        base = os.path.join("/dev/v4l", sub)
        if not os.path.isdir(base):
            continue
        try:
            for name in sorted(os.listdir(base)):
                p = os.path.join(base, name)
                if os.path.islink(p) and os.path.realpath(p) == want:
                    bucket.append(p)
        except OSError:
            pass
    return by_path, by_id


def _log_and_publish_usb_identity(device, video_path):
    """Resolve /dev/video*, log serial / fallback IDs, set private params."""
    if not video_path or not os.path.exists(video_path):
        return
    sysfs = _usb_identity_sysfs(video_path)
    udev = _usb_identity_udev(video_path)

    serial = (sysfs.get("serial") or "").strip()
    if not serial:
        serial = (udev.get("ID_SERIAL_SHORT") or udev.get("ID_USB_SERIAL_SHORT") or "").strip()
    if not serial:
        serial = (udev.get("ID_SERIAL") or udev.get("ID_USB_SERIAL") or "").strip()

    vendor = sysfs.get("idVendor") or udev.get("ID_VENDOR_ID") or ""
    product = sysfs.get("idProduct") or udev.get("ID_MODEL_ID") or ""
    bus = sysfs.get("busnum", "")
    devn = sysfs.get("devnum", "")

    human = []
    if sysfs.get("manufacturer"):
        human.append(sysfs["manufacturer"])
    if sysfs.get("product"):
        human.append(sysfs["product"])
    if udev.get("ID_VENDOR"):
        human.append(udev["ID_VENDOR"])
    if udev.get("ID_MODEL"):
        human.append(udev["ID_MODEL"])

    rospy.loginfo("USB camera device path: %s (OpenCV param was %r)", video_path, device)

    if serial:
        rospy.loginfo("USB serial: %s", serial)
    else:
        rospy.logwarn(
            "USB serial: (not reported by device — common for UVC). "
            "Use physical USB port or a udev rule matching idVendor/idProduct + path."
        )

    if vendor and product:
        rospy.loginfo("USB idVendor:idProduct = %s:%s  bus %s dev %s", vendor, product, bus, devn)
    elif human:
        rospy.loginfo("USB identity: %s", " | ".join(human))

    if udev.get("ID_PATH"):
        rospy.loginfo("udev ID_PATH=%s", udev["ID_PATH"])

    by_path, by_id = _v4l_stable_symlinks(video_path)
    if by_path:
        rospy.loginfo(
            "Stable V4L symlinks (use as ~device in launch): %s",
            ", ".join(by_path),
        )
    elif by_id:
        rospy.loginfo("V4L by-id symlinks: %s", ", ".join(by_id))
    rospy.set_param("~v4l_by_path", by_path)
    rospy.set_param("~v4l_by_id", by_id)

    # Short string for launch / sibling nodes (remap namespace per instance)
    parts = []
    if serial:
        parts.append("serial=" + serial)
    if vendor and product:
        parts.append("%s:%s" % (vendor, product))
    if bus and devn:
        parts.append("bus%s-dev%s" % (bus, devn))
    identity = " ".join(parts) if parts else video_path
    rospy.set_param("~usb_serial", serial)
    rospy.set_param("~usb_identity", identity)
    rospy.set_param("~usb_video_device", video_path)


def _resolve_intrinsics_path(path):
    p = (path or "").strip()
    if not p:
        return ""
    if os.path.isfile(p):
        return p
    try:
        import roslib.packages

        root = roslib.packages.get_pkg_dir("multicam_cameras")
        cand = os.path.join(root, p)
        if os.path.isfile(cand):
            return cand
    except Exception:
        pass
    return p


def _load_intrinsics_yaml(path):
    try:
        import yaml
    except ImportError:
        rospy.logerr("PyYAML required for ~intrinsics_config (rosdep: python3-yaml)")
        return None
    rp = _resolve_intrinsics_path(path)
    if not os.path.isfile(rp):
        rospy.logwarn("intrinsics_config not found: %s", path)
        return None
    with open(rp, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_camera_info_msg(cfg, frame_w, frame_h, frame_id, stamp):
    """Build CameraInfo from OpenCV CameraInfo-style intrinsics YAML; scale K/P if frame size != calib."""
    im = cfg.get("image") or {}
    w0 = int(im.get("width", frame_w))
    h0 = int(im.get("height", frame_h))
    sx = frame_w / float(w0) if w0 else 1.0
    sy = frame_h / float(h0) if h0 else 1.0
    scaled = abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3

    k_flat = list(cfg["camera_matrix"]["data"])
    if len(k_flat) != 9:
        raise ValueError("camera_matrix.data must have 9 elements")
    K = np.array(k_flat, dtype=np.float64).reshape(3, 3)
    K[0, 0] *= sx
    K[0, 1] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy

    d_flat = list(cfg["distortion_coefficients"]["data"])
    dm = (cfg.get("distortion_model") or "plumb_bob").strip()

    r_flat = list(cfg.get("rectification_matrix", {}).get("data", []))
    if len(r_flat) != 9:
        r_flat = [1, 0, 0, 0, 1, 0, 0, 0, 1]

    p_flat = list(cfg.get("projection_matrix", {}).get("data", []))
    if len(p_flat) != 12:
        p_flat = [
            float(K[0, 0]), 0.0, float(K[0, 2]), 0.0,
            0.0, float(K[1, 1]), float(K[1, 2]), 0.0,
            0.0, 0.0, 1.0, 0.0,
        ]
    else:
        P = np.array(p_flat, dtype=np.float64).reshape(3, 4)
        P[0, 0] *= sx
        P[0, 1] *= sx
        P[0, 2] *= sx
        P[0, 3] *= sx
        P[1, 0] *= sy
        P[1, 1] *= sy
        P[1, 2] *= sy
        P[1, 3] *= sy
        p_flat = P.flatten().tolist()

    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(frame_h)
    msg.width = int(frame_w)
    msg.distortion_model = dm
    msg.D = [float(x) for x in d_flat]
    msg.K = [float(x) for x in K.flatten()]
    msg.R = [float(x) for x in r_flat]
    msg.P = [float(x) for x in p_flat]
    msg.binning_x = 0
    msg.binning_y = 0
    msg.roi.x_offset = 0
    msg.roi.y_offset = 0
    msg.roi.height = 0
    msg.roi.width = 0
    msg.roi.do_rectify = False
    return msg, scaled, (w0, h0)


def _v4l2_set_ctrl(device, ctrl, value, label):
    """Set a control by name when OpenCV does not expose it (requires v4l-utils)."""
    path = _v4l2_device_path(device)
    if not path:
        rospy.logwarn("Cannot use v4l2-ctl for %s: device %r has no /dev/video* path", label, device)
        return
    try:
        r = subprocess.run(
            ["v4l2-ctl", "-d", path, "--set-ctrl", "%s=%s" % (ctrl, value)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError:
        rospy.logwarn("v4l2-ctl not found; install v4l-utils to use %s", label)
        return
    except subprocess.TimeoutExpired:
        rospy.logwarn("v4l2-ctl timeout setting %s", label)
        return
    if r.returncode == 0:
        rospy.loginfo("Camera %s = %s (v4l2-ctl %s)", label, value, ctrl)
    else:
        err = (r.stderr or r.stdout or "").strip()
        rospy.logwarn("v4l2-ctl rejected %s = %s: %s", label, value, err or "unknown error")


def configure_camera(cap, device, intrinsics=None):
    """Apply OpenCV / V4L2 controls (order matters for some UVC firmware)."""
    _apply_fourcc(cap, rospy.get_param("~fourcc", ""))

    width = int(rospy.get_param("~image_width", 0))
    height = int(rospy.get_param("~image_height", 0))
    if intrinsics and isinstance(intrinsics.get("image"), dict):
        im = intrinsics["image"]
        if width <= 0:
            width = int(im["width"])
        if height <= 0:
            height = int(im["height"])
    if width > 0:
        _try_set(cap, cv2.CAP_PROP_FRAME_WIDTH, width, "FRAME_WIDTH")
    if height > 0:
        _try_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, height, "FRAME_HEIGHT")

    fps_target = float(rospy.get_param("~fps", 30.0))
    if fps_target > 0:
        _try_set(cap, cv2.CAP_PROP_FPS, fps_target, "FPS")

    _apply_exposure_auto(cap, rospy.get_param("~exposure_auto", ""))
    _optional_float(cap, "~exposure", cv2.CAP_PROP_EXPOSURE, "EXPOSURE")
    _optional_float(cap, "~gain", cv2.CAP_PROP_GAIN, "GAIN")
    _optional_float(cap, "~brightness", cv2.CAP_PROP_BRIGHTNESS, "BRIGHTNESS")
    _optional_float(cap, "~contrast", cv2.CAP_PROP_CONTRAST, "CONTRAST")
    _optional_float(cap, "~saturation", cv2.CAP_PROP_SATURATION, "SATURATION")
    _optional_float(cap, "~hue", cv2.CAP_PROP_HUE, "HUE")

    _apply_wb_auto(cap, rospy.get_param("~wb_auto", ""))
    _optional_float(cap, "~wb_temperature", cv2.CAP_PROP_WB_TEMPERATURE, "WB_TEMPERATURE")

    _optional_float(cap, "~sharpness", cv2.CAP_PROP_SHARPNESS, "SHARPNESS")
    _optional_float(cap, "~gamma", cv2.CAP_PROP_GAMMA, "GAMMA")
    _optional_float(cap, "~backlight", cv2.CAP_PROP_BACKLIGHT, "BACKLIGHT")
    _optional_float(cap, "~zoom", cv2.CAP_PROP_ZOOM, "ZOOM")
    _optional_float(cap, "~focus", cv2.CAP_PROP_FOCUS, "FOCUS")
    _optional_float(cap, "~iris", cv2.CAP_PROP_IRIS, "IRIS")
    if hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
        _optional_float(cap, "~autofocus", cv2.CAP_PROP_AUTOFOCUS, "AUTOFOCUS")

    if rospy.has_param("~power_line_frequency"):
        _v4l2_set_ctrl(
            device,
            "power_line_frequency",
            int(rospy.get_param("~power_line_frequency")),
            "POWER_LINE_FREQUENCY",
        )
    if rospy.has_param("~exposure_dynamic_framerate"):
        _v4l2_set_ctrl(
            device,
            "exposure_dynamic_framerate",
            int(rospy.get_param("~exposure_dynamic_framerate")),
            "EXPOSURE_DYNAMIC_FRAMERATE",
        )

    # Some UVC firmware applies FPS only after other controls; retry quietly.
    if fps_target > 0:
        _probe_set(cap, cv2.CAP_PROP_FPS, fps_target)

    rw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    rh = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    rf = cap.get(cv2.CAP_PROP_FPS)
    rospy.loginfo(
        "Camera effective W=%s H=%s FPS=%s (from driver)",
        rw, rh, rf,
    )
    if fps_target > 0 and rf and rf > 0.1 and abs(rf - fps_target) > 0.5:
        rospy.logwarn(
            "Requested ~fps=%.3f but driver reports %.3f. OpenCV may not switch UVC frame "
            "interval for this mode — run on host: v4l2-ctl -d DEVICE --list-formats-ext "
            "(see Interval) or try another resolution/format.",
            fps_target,
            rf,
        )


def main():
    rospy.init_node("usb_camera_publisher")
    fallback_device = rospy.get_param("~device", 2)
    device = fallback_device
    yaml_path = rospy.get_param("~camera_devices_yaml", "").strip()
    entry_raw = rospy.get_param("~camera_devices_entry", None)
    if yaml_path and entry_raw is not None:
        try:
            entry_id = int(entry_raw)
            device = _device_from_camera_devices_yaml(yaml_path, entry_id)
            rospy.loginfo(
                "Using device from %s (cameras[%s]): %r",
                yaml_path,
                entry_id,
                device,
            )
        except Exception as ex:
            rospy.logwarn(
                "camera_devices_yaml %r entry %r: %s — using ~device fallback %r",
                yaml_path,
                entry_raw,
                ex,
                fallback_device,
            )
            device = fallback_device

    if isinstance(device, str) and device.strip().startswith("usb-"):
        try:
            vb = _get_v4l2_usb_bus()
            resolved = vb.resolve_bus_to_capture_device(device.strip())
            if resolved:
                rospy.loginfo("Resolved v4l2 Bus info %r -> %r", device, resolved)
                device = resolved
            else:
                rospy.logwarn(
                    "No Video Capture node found for v4l2 Bus info %r (v4l2-ctl / same machine?)",
                    device,
                )
        except Exception as ex:
            rospy.logwarn("v4l2 Bus info resolution failed: %s", ex)

    frame_id = rospy.get_param("~frame_id", "camera_front_optical_frame")
    fps_target = float(rospy.get_param("~fps", 30.0))

    if isinstance(device, str) and device.isdigit():
        device = int(device)

    cap = _open_capture(device)
    if not cap.isOpened():
        rospy.logerr("Cannot open camera device %r", device)
        if isinstance(device, int) or (
            isinstance(device, str)
            and (device.startswith("/dev/") or device.strip().startswith("usb-"))
        ):
            rospy.logerr(
                "Docker/devcontainer: map the host V4L device into the container "
                "(runArgs for e.g. /dev/video2); check ls -l /dev/video* and match ~device."
            )
        return 1

    video_path = _v4l2_device_path(device)
    if bool(rospy.get_param("~log_usb_identity", True)):
        _log_and_publish_usb_identity(device, video_path)

    intrinsics = None
    ic = rospy.get_param("~intrinsics_config", "").strip()
    if ic:
        intrinsics = _load_intrinsics_yaml(ic)
        if intrinsics:
            rospy.loginfo("Using intrinsics file for resolution (when W/H params are 0): %s", ic)

    configure_camera(cap, device, intrinsics)

    bridge = CvBridge()
    pub = rospy.Publisher("image", Image, queue_size=1)
    pub_info = None
    publish_ci = bool(rospy.get_param("~publish_camera_info", True))
    if publish_ci and intrinsics:
        pub_info = rospy.Publisher("camera_info", CameraInfo, queue_size=1, latch=True)
        rospy.loginfo("Publishing CameraInfo (remap camera_info:=e.g. /camera_front/camera_info)")
    elif publish_ci and not intrinsics:
        rospy.logwarn(
            "~publish_camera_info is true but ~intrinsics_config missing or invalid; "
            "skipping CameraInfo",
        )

    def shutdown():
        cap.release()

    rospy.on_shutdown(shutdown)
    rate = rospy.Rate(fps_target) if fps_target > 0 else None

    warned_scale = False
    suppress_jpeg_warnings = bool(rospy.get_param("~suppress_jpeg_warnings", True))

    rospy.loginfo(
        "usb_camera_publisher device=%r frame_id=%s (remap image:=... )",
        device,
        frame_id,
    )
    while not rospy.is_shutdown():
        with _suppress_native_stderr(suppress_jpeg_warnings):
            ok, frame = cap.read()
        if not ok or frame is None:
            rospy.logwarn_throttle(
                2.0,
                "Frame grab failed from %r — check USB bandwidth/hub, that this is the "
                "capture node (not metadata), no other process on the device, and "
                "rosrun multicam_cameras list_usb_cameras.py",
                device,
            )
            if rate:
                rate.sleep()
            continue
        try:
            msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        except Exception as ex:
            rospy.logerr("cv_bridge: %s", ex)
            if rate:
                rate.sleep()
            continue
        stamp = rospy.Time.now()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        pub.publish(msg)

        if pub_info is not None:
            fh, fw = frame.shape[:2]
            try:
                ci, scaled, wh0 = _build_camera_info_msg(intrinsics, fw, fh, frame_id, stamp)
            except Exception as ex:
                rospy.logerr_throttle(5.0, "CameraInfo build failed: %s", ex)
            else:
                if scaled and not warned_scale:
                    rospy.logwarn(
                        "CameraInfo K/P scaled from calibration %dx%d to frame %dx%d",
                        wh0[0],
                        wh0[1],
                        fw,
                        fh,
                    )
                    warned_scale = True
                pub_info.publish(ci)

        if rate:
            rate.sleep()
    return 0


if __name__ == "__main__":
    sys.exit(main())
