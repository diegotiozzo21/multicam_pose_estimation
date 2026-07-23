#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detect matching USB cameras and write multicam_cameras/config/camera_devices.yaml (+ regenerate launch).

Stores each camera as a **v4l2 Bus info** string (e.g. ``usb-0000:00:14.0-1.2``). That ID is tied to
the physical USB port and stays unique across reboots even when ``/dev/videoN`` numbers shuffle.

By default only USB devices with filters for USB id and manufacturer/product (defaults: any USB id; empty manufacturer/product) are considered (excludes e.g. SunplusIT ``HD Webcam``).

Writes ``num_cameras: N`` and ``cameras:`` keys ``0..N-1``. Then regenerates
``launch/usb_cameras_nodes.generated.launch`` and ``rviz/usb_cameras.generated.rviz``
unless ``--no-regenerate-launch``.

At runtime, ``usb_camera_publisher`` resolves Bus info via ``v4l2_usb_bus.py`` (needs v4l-utils).

Examples:
  rosrun multicam_cameras setup_usb_cameras.py --expect 8 --yes
  rosrun multicam_cameras setup_usb_cameras.py --dry-run
  rosrun multicam_cameras setup_usb_cameras.py --usb-id any --product "Other Cam" --substring
"""
from __future__ import print_function

import argparse
import datetime
import importlib.util
import os
import re
import shutil
import sys

try:
    import yaml
except ImportError:
    print("PyYAML required: pip install pyyaml  or  apt install python3-yaml", file=sys.stderr)
    raise SystemExit(1)

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)
import v4l2_usb_bus  # noqa: E402


def _default_output_path():
    try:
        import rospkg

        return os.path.join(rospkg.RosPack().get_path("multicam_cameras"), "config", "camera_devices.yaml")
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(here, "..", "config", "camera_devices.yaml"))


def _run_launch_generator(yaml_path, open_stagger_sec, launch_out=None, rviz_out=None):
    gen = os.path.join(_scripts_dir, "generate_usb_cameras_launch.py")
    spec = importlib.util.spec_from_file_location("generate_usb_cameras_launch", gen)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.write_usb_cameras_nodes_launch(
        yaml_path,
        output_path=launch_out,
        open_stagger_sec=open_stagger_sec,
        rviz_output_path=rviz_out,
        write_rviz=True,
    )


def _usb_sysfs_for_video(name):
    """name e.g. video0 -> dict from USB device parent (same idea as list_usb_cameras)."""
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


def _parse_usb_id(s):
    """Return (idVendor, idProduct) lowercase hex strings without 0x, or None to skip USB id filter."""
    if s is None:
        return None
    t = str(s).strip().lower()
    if t in ("", "any", "none", "-"):
        return None
    m = re.match(r"^([0-9a-f]{1,4}):([0-9a-f]{1,4})$", t.replace("0x", ""))
    if not m:
        raise ValueError("Invalid --usb-id %r (expected VID:PID e.g. abcd:1234)" % (s,))
    return m.group(1), m.group(2)


def _usb_id_matches(info, want):
    if want is None:
        return True
    wv, wp = want
    v = (info.get("idVendor") or "").strip().lower()
    p = (info.get("idProduct") or "").strip().lower()
    return v == wv and p == wp


def _names_match(info, manufacturer, product, substring):
    """If manufacturer/product are non-empty, require match on sysfs strings."""
    m = (info.get("manufacturer") or "").strip().lower()
    p = (info.get("product") or "").strip().lower()
    if substring:
        ok_m = (not manufacturer) or (manufacturer.strip().lower() in m)
        ok_p = (not product) or (product.strip().lower() in p)
        return ok_m and ok_p
    ok_m = (not manufacturer) or (m == manufacturer.strip().lower())
    ok_p = (not product) or (p == product.strip().lower())
    return ok_m and ok_p


def _which_v4l2():
    return shutil.which("v4l2-ctl") is not None


def enumerate_candidates(usb_id, manufacturer, product, substring):
    root = "/sys/class/video4linux"
    if not os.path.isdir(root):
        print("No %s (not Linux?)" % root, file=sys.stderr)
        return []

    names = sorted(
        n for n in os.listdir(root) if n.startswith("video") and n[5:].isdigit()
    )
    out = []
    for name in names:
        dev = "/dev/%s" % name
        if not os.path.exists(dev):
            continue
        if not v4l2_usb_bus.has_video_capture(dev):
            continue
        info = _usb_sysfs_for_video(name)
        if not _usb_id_matches(info, usb_id):
            continue
        if not _names_match(info, manufacturer, product, substring):
            continue
        bus_info = v4l2_usb_bus.bus_info_for_device(dev)
        if not bus_info:
            continue
        out.append(
            {
                "video_name": name,
                "dev": dev,
                "bus_info": bus_info,
                "product": (info.get("product") or "").strip(),
                "manufacturer": (info.get("manufacturer") or "").strip(),
                "usb": info,
            }
        )
    seen_bi = set()
    deduped = []
    for row in out:
        bi = row["bus_info"]
        if bi in seen_bi:
            continue
        seen_bi.add(bi)
        deduped.append(row)
    return deduped


def build_yaml_doc(cameras_rows):
    """cameras_rows: ordered list of dicts with 'bus_info'; keys 0..len-1."""
    n = len(cameras_rows)
    cams = {}
    for i, row in enumerate(cameras_rows):
        cams[i] = {
            "device": row["bus_info"],
            "camera_ns": "/camera_%d" % i,
            "frame_id": "camera_%d_optical_frame" % i,
        }
    header = (
        "# Stable mapping: logical camera ID -> V4L device path and ROS namespace.\n"
        "# Read at runtime by usb_camera_publisher and multicam_calibration launch files.\n"
        "# multicam_calibration (intrinsic/extrinsic) and multicam_cube_pose read this file.\n"
        "#\n"
        "# Auto-generated by multicam_cameras/scripts/setup_usb_cameras.py on %s\n"
        "# Each ``device`` is a v4l2 Bus info string (e.g. usb-0000:00:14.0-1.2) — stable for the same USB port.\n"
        "# It is resolved to /dev/video* at runtime (see v4l2_usb_bus.py). Re-run after replugging to different ports.\n"
        "# num_cameras must match len(cameras). Regenerate launch: rosrun multicam_cameras generate_usb_cameras_launch.py\n"
        "#\n"
        "# camera_ns must match the topic prefix (e.g. /camera_0 -> /camera_0/image_raw).\n"
        "# frame_id should match the optical frame you use in URDF / TF for that camera.\n"
        "# RViz: usb_cameras.generated.rviz is regenerated with the launch (N Image panels).\n"
        % datetime.datetime.now().isoformat(timespec="seconds")
    )
    data = {"num_cameras": n, "cameras": cams}
    return header, data


def main():
    p = argparse.ArgumentParser(
        description="Write camera_devices.yaml (v4l2 Bus info) for N matching USB cameras."
    )
    p.add_argument(
        "-o",
        "--output",
        default=_default_output_path(),
        help="Output YAML path (default: multicam_cameras/config/camera_devices.yaml)",
    )
    p.add_argument(
        "--usb-id",
        default="any",
        metavar="VID:PID",
        help="USB idVendor:idProduct (default any). Use 'any' to skip this filter.",
    )
    p.add_argument(
        "--manufacturer",
        default="",
        help="Exact sysfs manufacturer (default: empty = skip). Empty skips that field in name check.",
    )
    p.add_argument(
        "--product",
        default="",
        help="Exact sysfs product (default: empty = skip). Empty skips that field in name check.",
    )
    p.add_argument(
        "--substring",
        action="store_true",
        help="Use case-insensitive substring match for --manufacturer / --product (weaker).",
    )
    p.add_argument(
        "--min",
        type=int,
        default=1,
        metavar="N",
        help="Minimum number of matching cameras (default: 1)",
    )
    p.add_argument(
        "--max",
        type=int,
        default=None,
        metavar="N",
        help="If more cameras match, keep only the first N after sorting (by bus_info)",
    )
    p.add_argument(
        "--expect",
        type=int,
        default=None,
        metavar="N",
        help="If set, exit with error unless exactly N cameras match",
    )
    p.add_argument(
        "--open-stagger",
        type=float,
        default=2.0,
        metavar="SEC",
        help="Passed to launch generator: sleep i*SEC before starting camera i (default 2)",
    )
    p.add_argument(
        "--no-regenerate-launch",
        action="store_true",
        help="Do not rewrite usb_cameras_nodes.generated.launch after writing YAML",
    )
    p.add_argument(
        "--launch-output",
        default=None,
        help="Override path for generated launch (default: multicam_cameras/launch/usb_cameras_nodes.generated.launch)",
    )
    p.add_argument(
        "--rviz-output",
        default=None,
        help="Override path for generated RViz (default: multicam_cameras/rviz/usb_cameras.generated.rviz)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print matches and YAML to stdout; do not write files",
    )
    p.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Overwrite output file without confirmation",
    )
    args = p.parse_args()

    if not _which_v4l2():
        print("v4l2-ctl not found. Install v4l-utils (e.g. apt install v4l-utils).", file=sys.stderr)
        return 1

    try:
        usb_want = _parse_usb_id(args.usb_id)
    except ValueError as ex:
        print(ex, file=sys.stderr)
        return 1

    man = (args.manufacturer or "").strip()
    prod = (args.product or "").strip()

    rows = enumerate_candidates(usb_want, man, prod, args.substring)
    rows.sort(key=lambda r: r["bus_info"])

    if args.max is not None and len(rows) > args.max:
        print(
            "Note: %d matches; keeping first %d after sort (--max)." % (len(rows), args.max),
            file=sys.stderr,
        )
        rows = rows[: args.max]

    if len(rows) < args.min:
        print(
            "Need at least %d matching cameras; found %d.\n"
            "Filters: usb_id=%s  manufacturer=%r  product=%r  substring=%s\n"
            % (
                args.min,
                len(rows),
                args.usb_id if usb_want is not None else "any",
                man or "(skip)",
                prod or "(skip)",
                args.substring,
            ),
            file=sys.stderr,
        )
        if rows:
            print("Matches:", file=sys.stderr)
            for r in rows:
                u = r.get("usb") or {}
                print(
                    "  %s  %s:%s  %r / %r  bus_info=%s"
                    % (
                        r["dev"],
                        u.get("idVendor", "?"),
                        u.get("idProduct", "?"),
                        r.get("manufacturer", ""),
                        r.get("product", ""),
                        r["bus_info"],
                    ),
                    file=sys.stderr,
                )
        print(
            "\nTip: `rosrun multicam_cameras list_usb_cameras.py` — check idVendor:idProduct. "
            "Use --usb-id any or --expect / --min / --max as needed.",
            file=sys.stderr,
        )
        return 1

    if args.expect is not None and len(rows) != args.expect:
        print(
            "Expected exactly %d cameras (--expect); found %d. Adjust filters or hardware.\n"
            % (args.expect, len(rows)),
            file=sys.stderr,
        )
        for r in rows:
            print("  %s  %s" % (r["dev"], r["bus_info"]), file=sys.stderr)
        return 1

    chosen = rows
    header, data = build_yaml_doc(chosen)
    text = header + "\n" + yaml.safe_dump(data, default_flow_style=False, sort_keys=False, allow_unicode=True)

    if args.dry_run:
        print(text)
        return 0

    out_path = os.path.abspath(args.output)
    parent = os.path.dirname(out_path)
    if parent and not os.path.isdir(parent):
        print("Directory does not exist: %s" % parent, file=sys.stderr)
        return 1

    if os.path.isfile(out_path) and not args.yes:
        print("File exists: %s" % out_path)
        try:
            ans = input("Overwrite? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("", file=sys.stderr)
            return 1
        if ans not in ("y", "yes"):
            print("Aborted.")
            return 1

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)

    print("Wrote %s (%d cameras)" % (out_path, len(chosen)))
    for i, r in enumerate(chosen):
        print("  camera %d: %s  (capture %s)" % (i, r["bus_info"], r["dev"]))

    if not args.no_regenerate_launch:
        try:
            _run_launch_generator(
                out_path,
                args.open_stagger,
                launch_out=args.launch_output,
                rviz_out=args.rviz_output,
            )
            print(
                "Regenerated launch and RViz preview (%d cameras / Image panels)." % len(chosen)
            )
        except Exception as ex:
            print("Warning: could not regenerate launch: %s" % ex, file=sys.stderr)
            print(
                "Run manually: rosrun multicam_cameras generate_usb_cameras_launch.py --camera-yaml %s -y"
                % out_path,
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
