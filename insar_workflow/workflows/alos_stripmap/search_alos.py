#!/usr/bin/env python3
"""Search ASF for ALOS-1 PALSAR L1.0 over the project AOI."""
from __future__ import annotations

import argparse
import sys

from insar_workflow.common.asf_alos import search_alos, write_inventory
from insar_workflow.utils.project_config import get_alos_config, resolve_project_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search ASF for ALOS-1 L1.0 granules")
    parser.add_argument("--inventory", default=None,
                        help="Output CSV path (default: data/raw/alos_inventory.csv)")
    parser.add_argument("--cmr-timeout", type=int, default=120)
    args = parser.parse_args(argv)

    alos = get_alos_config()
    inv = args.inventory or alos.get("inventory_csv", "data/raw/alos_inventory.csv")
    inv_path = resolve_project_path(inv)

    print("Searching ASF for ALOS-1 L1.0 ...")
    results = search_alos(cmr_timeout=args.cmr_timeout)
    print("Found %d unique granules" % len(results))
    if not results:
        return 1

    df = write_inventory(results, inv_path)
    print("Wrote %s" % inv_path)
    total_gb = df["Size (MB)"].sum() / 1024
    print("Total size: %.2f GB" % total_gb)
    if "Path" in df.columns:
        print("Paths:", df["Path"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
