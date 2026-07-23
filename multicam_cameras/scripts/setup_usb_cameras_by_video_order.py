#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate camera_devices.yaml mapping logical IDs by ascending /dev/videoX.

This variant uses helpers from setup_usb_cameras.py, but ordering is based on the numeric
video device index (video4 < video6 < video8), so mapping follows:
camera_0 -> lowest /dev/videoX, camera_1 -> next, etc.
"""
from __future__ import print_function

import argparse
import os
import re
import sys

try:
    import yaml
except ImportError:
    print("PyYAML required: pip install pyyaml  or  apt install python3-yaml", file=sys.stderr)
    raise SystemExit(1)

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)
import setup_usb_cameras as base  # noqa: E402


def _video_index(row):
    name = row.get("video_name", "")
    m = re.match(r"^video(\d+)$", str(name))
    if m:
        return int(m.group(1))
    dev = row.get("dev", "")
    m = re.match(r"^/dev/video(\d+)$", str(dev))
    if m:
        return int(m.group(1))
    return 10**9


def main():
    p = argparse.ArgumentParser(
        description=(
            "Write camera_devices.yaml for matching USB cameras, "
            "ordered by ascending /dev/videoX."
        )
    )
    p.add_argument(
        "-o",
        "--output",
        default=base._default_output_path(),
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
        help="If more cameras match, keep only the first N after sorting by /dev/videoX.",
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

    if not base._which_v4l2():
        print("v4l2-ctl not found. Install v4l-utils (e.g. apt install v4l-utils).", file=sys.stderr)
        return 1

    try:
        usb_want = base._parse_usb_id(args.usb_id)
    except ValueError as ex:
        print(ex, file=sys.stderr)
        return 1

    man = (args.manufacturer or "").strip()
    prod = (args.product or "").strip()

    rows = base.enumerate_candidates(usb_want, man, prod, args.substring)
    rows.sort(key=lambda r: (_video_index(r), r.get("video_name", "")))

    if args.max is not None and len(rows) > args.max:
        print(
            "Note: %d matches; keeping first %d after /dev/videoX sort (--max)." % (len(rows), args.max),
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

    header, data = base.build_yaml_doc(rows)
    header += (
        "# Ordering policy (this script): logical IDs follow ascending /dev/videoX.\n"
        "# This order may change after reboot/replug if Linux renumbers video devices.\n"
    )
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

    print("Wrote %s (%d cameras)" % (out_path, len(rows)))
    for i, r in enumerate(rows):
        print("  camera %d: %s  (capture %s)" % (i, r["bus_info"], r["dev"]))

    if not args.no_regenerate_launch:
        try:
            base._run_launch_generator(
                out_path,
                args.open_stagger,
                launch_out=args.launch_output,
                rviz_out=args.rviz_output,
            )
            print(
                "Regenerated launch and RViz preview (%d cameras / Image panels)." % len(rows)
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
