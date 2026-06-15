#!/usr/bin/env python3
"""
Run Dolphin displacement for one track, optionally splitting GPU-heavy phase linking
from CPU SNAPHU unwrap so JAX releases VRAM between steps.

When ``release_gpu_after_phase_linking`` is true in config.yaml (default for split runs):
  1. Subprocess: phase linking + burst stitching only (``run_unwrap: false``).
  2. Subprocess: resume with full config — skips existing phase-link products, unwraps,
     inverts timeseries. Phase 2 sets ``gpu_enabled: false`` (SNAPHU/timeseries are CPU).

Usage (from project root, e.g. /d/loma):
  python /d/searles/src/workflows/cslc_dolphin/run_dolphin_track.py T035
  python /d/searles/src/workflows/cslc_dolphin/run_dolphin_track.py T115
"""

from __future__ import annotations

import copy
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


from insar_workflow.utils.project_config import (
    DEFAULT_CONFIG_PATH,
    get_dolphin_config,
    load_project_config,
)

# Set via argv[1] when invoked directly.
TRACK = sys.argv[1] if len(sys.argv) > 1 else ""


def _log_gpu_memory(label: str) -> None:
    if shutil.which("nvidia-smi") is None:
        return
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        print(f"[GPU {label}] {out} MiB used / total")
    except subprocess.CalledProcessError:
        pass


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _run_dolphin(config_path: Path, label: str) -> None:
    print(f"\n=== Dolphin {label}: {config_path} ===")
    _log_gpu_memory(f"before {label}")
    subprocess.run(["dolphin", "run", str(config_path)], check=True)
    _log_gpu_memory(f"after {label}")


def run_track(track: str) -> None:
    if not track:
        print("Usage: run_dolphin_track.py T035|T115|...", file=sys.stderr)
        sys.exit(1)

    proj_conf = load_project_config()
    dolphin_cfg = get_dolphin_config(proj_conf)
    active_root = DEFAULT_CONFIG_PATH.parent

    configs_dir = active_root / dolphin_cfg.get("configs_dir", "results/configs")
    config_path = configs_dir / f"dolphin_config_{track}.yaml"
    if not config_path.is_file():
        print(f"Missing Dolphin config: {config_path}", file=sys.stderr)
        print("Run setup_dolphin.py first.", file=sys.stderr)
        sys.exit(1)

    split_gpu = bool(dolphin_cfg.get("release_gpu_after_phase_linking", True))
    gpu_after_pl = bool(dolphin_cfg.get("gpu_enabled_after_phase_linking", False))

    if not split_gpu:
        _run_dolphin(config_path, "full workflow")
        return

    temp_dir = active_root / "data/temp/dolphin"
    temp_dir.mkdir(parents=True, exist_ok=True)

    base = _load_yaml(config_path)

    phase1 = copy.deepcopy(base)
    phase1.setdefault("unwrap_options", {})["run_unwrap"] = False

    phase1_path = temp_dir / f"dolphin_config_{track}_phase_linking.yaml"
    _write_yaml(phase1_path, phase1)

    print(
        f"Split-GPU mode for {track}: phase linking in subprocess, "
        "then unwrap/timeseries after VRAM release."
    )
    _run_dolphin(phase1_path, "phase linking + stitching")

    phase2 = copy.deepcopy(base)
    phase2.setdefault("worker_settings", {})["gpu_enabled"] = gpu_after_pl

    phase2_path = temp_dir / f"dolphin_config_{track}_unwrap.yaml"
    _write_yaml(phase2_path, phase2)

    _run_dolphin(phase2_path, "unwrap + timeseries (resume)")
    print(f"\n{track} workflow complete.")


if __name__ == "__main__":
    run_track(TRACK)
