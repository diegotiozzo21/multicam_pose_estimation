#!/usr/bin/env python3
"""List V4L USB cameras with sysfs USB identity and stable /dev/v4l symlinks.

Run (no ROS master needed):
  rosrun multicam_cameras list_usb_cameras.py
  # or: python3 $(rospack find multicam_cameras)/scripts/list_usb_cameras.py

Use the printed /dev/v4l/by-path/... entries as ~device in launch for stable mapping
when two cameras share the same VID:PID and have no USB serial.

To write camera_devices.yaml (v4l2 Bus info per camera): setup_usb_cameras.py
To list Bus info for capture nodes: rosrun multicam_cameras v4l2_usb_bus.py --list
"""
from __future__ import print_function

import os
import subprocess
import sys


def _v4l2_has_video_capture(dev):
    """True if v4l2-ctl reports Video Capture; False if not; None if unknown."""
    try:
        r = subprocess.run(
            ["v4l2-ctl", "-d", dev, "--info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3,
            universal_newlines=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    for line in r.stdout.splitlines():
        if line.strip() == "Video Capture":
            return True
    return False


def _usb_sysfs_for_video(name):
    """name e.g. video0 -> dict from USB device parent."""
    dev_link = os.path.join("/sys/class/video4linux", name, "device")
    if not os.path.isdir(dev_link):
        return {}
    cur = os.path.realpath(dev_link)
    for _ in range(16):
        if os.path.isfile(os.path.join(cur, "idVendor")):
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


def _symlinks_in_dir(dev_realpath, subdir):
    """List entries in /dev/v4l/subdir that resolve to dev_realpath."""
    base = os.path.join("/dev/v4l", subdir)
    if not os.path.isdir(base):
        return []
    want = os.path.realpath(dev_realpath)
    found = []
    try:
        for name in sorted(os.listdir(base)):
            p = os.path.join(base, name)
            if os.path.islink(p) and os.path.realpath(p) == want:
                found.append(p)
    except OSError:
        pass
    return found


def main():
    root = "/sys/class/video4linux"
    if not os.path.isdir(root):
        print("No %s (not Linux or no V4L?)" % root, file=sys.stderr)
        return 1

    names = sorted(
        n for n in os.listdir(root) if n.startswith("video") and n[5:].isdigit()
    )
    if not names:
        print("No video* devices under %s" % root)
        return 0

    # Group by USB bus+dev — same physical device often exposes video0 + video1 (meta/capture).
    usb_groups = {}
    for name in names:
        info = _usb_sysfs_for_video(name)
        key = (
            info.get("busnum", ""),
            info.get("devnum", ""),
            info.get("idVendor", ""),
            info.get("idProduct", ""),
        )
        if key[0] and key[1]:
            usb_groups.setdefault(key, []).append(name)

    print("V4L devices (use by-path in launch when serial is missing):\n")
    for name in names:
        dev = "/dev/%s" % name
        if not os.path.exists(dev):
            continue
        info = _usb_sysfs_for_video(name)
        real = os.path.realpath(dev)
        by_path = _symlinks_in_dir(dev, "by-path")
        by_id = _symlinks_in_dir(dev, "by-id")

        print("=" * 72)
        print("  %s  ->  %s" % (dev, real))
        if info:
            print(
                "  USB  %s:%s  bus %s  dev %s"
                % (
                    info.get("idVendor", "?"),
                    info.get("idProduct", "?"),
                    info.get("busnum", "?"),
                    info.get("devnum", "?"),
                )
            )
            if info.get("serial"):
                print("  serial  %s" % info["serial"])
            else:
                print("  serial  (none — use by-path below)")
            man, prod = info.get("manufacturer", ""), info.get("product", "")
            if man or prod:
                print("  %s  %s" % (man, prod))
        else:
            print("  (no USB sysfs — not a USB camera?)")

        cap = _v4l2_has_video_capture(dev)
        if cap is True:
            print("  Video Capture: yes (use this node for usb_camera_publisher)")
        elif cap is False:
            print(
                "  Video Capture: no — metadata/other; do not use; try sibling /dev/videoN"
            )
        else:
            print(
                "  Video Capture: unknown (install v4l-utils for v4l2-ctl to show)"
            )

        if by_path:
            print("  Stable paths (by-path):")
            for p in by_path:
                print("    %s" % p)
        else:
            print("  /dev/v4l/by-path  (not present — use host udev or /dev/videoN)")

        if by_id:
            print("  by-id:")
            for p in by_id:
                print("    %s" % p)

        key = (
            info.get("busnum", ""),
            info.get("devnum", ""),
            info.get("idVendor", ""),
            info.get("idProduct", ""),
        )
        if key[0] and key[1] and len(usb_groups.get(key, [])) > 1:
            sibs = ", ".join("/dev/%s" % x for x in sorted(usb_groups[key]))
            print(
                "  NOTE: same USB device as %s — pick ONE /dev with Video Capture: yes above."
                % sibs
            )

        print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
