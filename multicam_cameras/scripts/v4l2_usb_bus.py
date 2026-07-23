#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v4l2 Bus info strings (e.g. usb-0000:00:14.0-1.2) <-> /dev/video* capture nodes.

Used by setup_usb_cameras.py and usb_camera_publisher.py.
Requires v4l-utils (v4l2-ctl).
"""
from __future__ import print_function

import argparse
import os
import subprocess
import sys


def _v4l2_run_info(dev):
    """Return stdout from v4l2-ctl -d dev --info (or -D), or empty string."""
    for extra in (["--info"], ["-D"]):
        try:
            r = subprocess.run(
                ["v4l2-ctl", "-d", dev] + extra,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=4,
                universal_newlines=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        if r.returncode == 0 and r.stdout:
            return r.stdout
    return ""


def bus_info_for_device(dev_path):
    """Return v4l2 Bus info string (e.g. usb-0000:00:14.0-1.2) or None."""
    text = _v4l2_run_info(dev_path)
    if not text:
        return None
    for line in text.splitlines():
        low = line.lower()
        if "bus info" in low and ":" in line:
            return line.split(":", 1)[1].strip() or None
    return None


def has_video_capture(dev_path):
    text = _v4l2_run_info(dev_path)
    if not text:
        return False
    for line in text.splitlines():
        if line.strip() == "Video Capture":
            return True
    return False


def resolve_bus_to_capture_device(bus_info):
    """Map Bus info string to a /dev/video* node with Video Capture, or None."""
    if not bus_info or not isinstance(bus_info, str):
        return None
    want = bus_info.strip()
    if not want.startswith("usb-"):
        return None
    root = "/sys/class/video4linux"
    if not os.path.isdir(root):
        return None
    names = sorted(
        n for n in os.listdir(root) if n.startswith("video") and n[5:].isdigit()
    )
    for name in names:
        dev = "/dev/%s" % name
        if not os.path.exists(dev):
            continue
        if not has_video_capture(dev):
            continue
        bi = bus_info_for_device(dev)
        if bi == want:
            return dev
    return None


def resolve_v4l_device_for_open(device):
    """If ``device`` is a v4l2 Bus info string, return /dev/videoN; else return ``device`` unchanged."""
    if isinstance(device, str):
        s = device.strip()
        if s.startswith("usb-"):
            r = resolve_bus_to_capture_device(s)
            if r:
                return r
    return device


def main():
    p = argparse.ArgumentParser(description="Resolve v4l2 Bus info to /dev/video*")
    p.add_argument(
        "bus_info",
        nargs="?",
        help='e.g. usb-0000:00:14.0-1.2 (or use --list)',
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="Print bus info for each Video Capture /dev/video*",
    )
    args = p.parse_args()
    if args.list:
        root = "/sys/class/video4linux"
        if not os.path.isdir(root):
            print("No /sys/class/video4linux", file=sys.stderr)
            return 1
        names = sorted(
            n for n in os.listdir(root) if n.startswith("video") and n[5:].isdigit()
        )
        for name in names:
            dev = "/dev/%s" % name
            if not os.path.exists(dev):
                continue
            if not has_video_capture(dev):
                continue
            bi = bus_info_for_device(dev)
            print("%s\t%s" % (dev, bi or "?"))
        return 0
    if not args.bus_info:
        p.print_help()
        return 1
    out = resolve_bus_to_capture_device(args.bus_info)
    if not out:
        print("No capture device for %r" % args.bus_info, file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
