#!/usr/bin/env python3
"""Download ALOS-1 PALSAR L1.0 granules listed in the inventory CSV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from insar_workflow.common.asf_alos import (
    _download_from_inventory,
    search_alos,
    write_inventory,
)
from insar_workflow.utils.project_config import get_alos_config, resolve_project_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download ALOS-1 L1.0 from ASF")
    parser.add_argument("--inventory", default=None,
                        help="Inventory CSV (default: search first)")
    parser.add_argument("--refresh-search", action="store_true",
                        help="Re-run ASF search before downloading")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)

    alos = get_alos_config()
    data_dir = resolve_project_path(alos.get("data_dir", "data/sar/alos"))
    inv_rel = alos.get("inventory_csv", "data/raw/alos_inventory.csv")
    inv_path = resolve_project_path(args.inventory or inv_rel)
    n_workers = args.workers or int(alos.get("parallel_downloads", 2))

    if args.refresh_search or not inv_path.is_file():
        results = search_alos()
        if not results:
            print("No ALOS granules found.")
            return 1
        write_inventory(results, inv_path)
    elif not inv_path.is_file():
        print("No inventory at %s — run search first." % inv_path)
        return 1

    paths = _download_from_inventory(
        inv_path, data_dir, n_workers,
        alos.get("date_start"), alos.get("date_end"),
    )
    print("Download complete: %d zip files in %s" % (len(paths), data_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
