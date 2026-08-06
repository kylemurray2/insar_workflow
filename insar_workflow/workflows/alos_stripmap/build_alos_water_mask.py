#!/usr/bin/env python3
"""Build land-cover water mask on ALOS stripmap geometry (post-reference)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from insar_workflow.utils.project_config import (
    get_alos_config,
    load_project_config,
    resolve_project_path,
)
from insar_workflow.workflows.alos_stripmap.alos_geom import build_alos_water_mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build geom_reference/waterMask.rdr for an ALOS stripmap stack",
    )
    parser.add_argument(
        "--stack-dir",
        default=None,
        help="ISCE work dir (default: alos.work_dir from config.yaml)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if waterMask.rdr already exists",
    )
    args = parser.parse_args(argv)

    cfg = load_project_config()
    alos = get_alos_config(cfg)
    stack_dir = resolve_project_path(args.stack_dir or alos.get("work_dir", "results/alos_stack"))
    geom_dir = stack_dir / "geom_reference"
    if not geom_dir.is_dir():
        raise FileNotFoundError("Missing geometry dir: %s" % geom_dir)

    out = build_alos_water_mask(geom_dir, force=args.force, config_dict=cfg)
    if out is None:
        print("No water mask built (dolphin.water_mask.enabled or landcover_file missing)")
        return 1
    print("Wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
