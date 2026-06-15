"""
Apply mintpy.* from config.yaml to results/configs/mintpy_config_T*.txt.

Run this after editing config.yaml (dates, coherence, compute workers) and before
smallbaselineApp.py so MintPy sees the same parameters.

setup_dolphin.py also calls sync_mintpy_template_configs; use this script when you
change config.yaml without re-running the full Dolphin setup.

Override config path: SEARLES_CONFIG=/path/to/config.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


# Default project config; override with SEARLES_CONFIG for alternate YAML.
_CONFIG_ENV = "SEARLES_CONFIG"

from insar_workflow.utils.project_config import (
    DEFAULT_CONFIG_PATH,
    format_mintpy_network_date,
    get_active_project_root,
    get_dolphin_config,
    get_mintpy_config,
    get_unwrapping_method,
    load_project_config,
    sync_mintpy_template_configs,
    write_mintpy_track_configs,
)


def _config_path() -> Path:
    override = os.environ.get(_CONFIG_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_CONFIG_PATH


def main() -> None:
    cfg_path = _config_path()
    if not cfg_path.is_file():
        print(f"Error: config not found: {cfg_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_project_config(cfg_path)
    mint = get_mintpy_config(cfg)
    root = get_active_project_root()
    cdir = root / get_dolphin_config(cfg).get("configs_dir", "results/configs")
    written = write_mintpy_track_configs(cfg, cdir)
    touched = sync_mintpy_template_configs(cfg, cdir)
    if written:
        print("MintPy configs written:")
        for p in written:
            print(f"  {p}")

    print(f"Read: {cfg_path}")
    print(
        "mintpy section → written as: "
        f"mintpy.network.startDate={format_mintpy_network_date(mint.get('date_start'))}, "
        f"endDate={format_mintpy_network_date(mint.get('date_end'))}, "
        f"minCoherence={mint.get('network_min_coherence')}, "
        f"coherenceBased={mint.get('network_coherence_based')}, "
        f"cluster={mint.get('compute_cluster')}, numWorker={mint.get('num_worker')}"
    )
    if touched:
        print("Updated:")
        for p in touched:
            print(f"  {p}")
    else:
        print("No mintpy_config_T*.txt files under results/configs/ (nothing written).")

    uw = get_unwrapping_method(cfg).lower()
    if uw in ("pdcnf", "none", "icu"):
        print(
            "\nNote: unwrapping.method is "
            f"{uw!r}. For MintPy, either use snaphu in Dolphin or run "
            "src/workflows/cslc_dolphin/pdcnf_unwrap_dolphin_track.py after dolphin run.\n",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
