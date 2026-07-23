#!/usr/bin/env python3
"""Publish static TF for USB camera optical frames from camera_extrinsics.yaml.

Use with RViz (TF display) to visualize calibrated geometry: reference camera at
the fixed frame; other cameras as children.  Matches extrinsic_calibrator_gtsam.py output:
when anchored_to_marker is false, T_world_cam is T_ref<-cam (p_ref = T @ p_cam),
reference_frame names the ref camera; when true, parent is reference_frame (e.g.
marker_0) and T_world_cam is pose of each optical frame in that parent.

Keeps the node alive so /tf_static subscribers (RViz) receive latched transforms.
"""
import sys

import numpy as np
import rospy
import yaml
import tf.transformations as tft
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster


def _T_to_stamped(parent, child, T, stamp):
    ts = TransformStamped()
    ts.header.stamp = stamp
    ts.header.frame_id = parent
    ts.child_frame_id = child
    ts.transform.translation.x = float(T[0, 3])
    ts.transform.translation.y = float(T[1, 3])
    ts.transform.translation.z = float(T[2, 3])
    q = tft.quaternion_from_matrix(T)
    ts.transform.rotation.x = float(q[0])
    ts.transform.rotation.y = float(q[1])
    ts.transform.rotation.z = float(q[2])
    ts.transform.rotation.w = float(q[3])
    return ts


def _optical_frame(cam_name, suffix):
    if cam_name.endswith("_optical_frame"):
        return cam_name
    return "{}{}".format(cam_name, suffix)


def load_extrinsics(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return yaml.safe_load(f)


def build_transforms(data, optical_suffix):
    anchored = bool(data.get("anchored_to_marker", False))
    ref_cam = data.get("reference_camera", "camera_0")
    ref_frame_yaml = data.get("reference_frame", ref_cam)
    cams = data.get("cameras") or {}

    msgs = []
    stamp = rospy.Time(0)

    if anchored:
        parent = ref_frame_yaml
        for cam_name in sorted(cams.keys()):
            T_flat = cams[cam_name].get("T_world_cam")
            if not T_flat or len(T_flat) != 16:
                rospy.logwarn("Skipping %s: invalid T_world_cam", cam_name)
                continue
            T = np.array(T_flat, dtype=np.float64).reshape(4, 4)
            child = _optical_frame(cam_name, optical_suffix)
            msgs.append(_T_to_stamped(parent, child, T, stamp))
    else:
        parent = _optical_frame(ref_cam, optical_suffix)
        for cam_name in sorted(cams.keys()):
            T_flat = cams[cam_name].get("T_world_cam")
            if not T_flat or len(T_flat) != 16:
                rospy.logwarn("Skipping %s: invalid T_world_cam", cam_name)
                continue
            T = np.array(T_flat, dtype=np.float64).reshape(4, 4)
            child = _optical_frame(cam_name, optical_suffix)
            if cam_name == ref_cam:
                if np.allclose(T, np.eye(4), atol=1e-9):
                    continue
                rospy.logwarn(
                    "%s is reference but T_world_cam is not identity; publishing anyway.",
                    cam_name,
                )
            msgs.append(_T_to_stamped(parent, child, T, stamp))

    return msgs, anchored, ref_frame_yaml, ref_cam


def main():
    rospy.init_node("publish_extrinsic_camera_tf")
    path = rospy.get_param("~extrinsics", "")
    if not path:
        rospy.logerr("~extrinsics param must point to camera_extrinsics.yaml")
        return 1
    optical_suffix = rospy.get_param("~optical_suffix", "_optical_frame")

    try:
        data = load_extrinsics(path)
    except Exception as ex:
        rospy.logerr("Failed to load %s: %s", path, ex)
        return 1

    msgs, anchored, ref_frame_yaml, ref_cam = build_transforms(data, optical_suffix)
    if not msgs:
        rospy.logerr("No transforms to publish (empty or invalid cameras:).")
        return 1

    br = StaticTransformBroadcaster()
    br.sendTransform(msgs)

    for m in msgs:
        rospy.loginfo("TF static: %s -> %s", m.header.frame_id, m.child_frame_id)

    if anchored:
        rospy.loginfo(
            "Anchored to marker. Set RViz Fixed Frame to %r (reference_frame).",
            ref_frame_yaml,
        )
    else:
        rospy.loginfo(
            "Relative to %s. Set RViz Fixed Frame to %r.",
            ref_cam,
            _optical_frame(ref_cam, optical_suffix),
        )

    rospy.spin()
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
