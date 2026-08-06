#!/usr/bin/env python3
"""Prepare ALOS-1 raw data and generate ISCE2 stackStripMap run files."""
from __future__ import annotations

import argparse
import glob
import math
import os
import subprocess
import sys
from pathlib import Path

from insar_workflow.workflows.alos_stripmap.alos_geom import strip_create_water_mask_in_configs
from insar_workflow.utils.project_config import (
    assert_isce_unwrapping_method,
    get_alos_config,
    get_active_project_root,
    load_project_config,
    resolve_project_path,
)


def _find_dem(dem_dir: Path) -> Path:
    cands = sorted(dem_dir.glob("*.dem.wgs84"))
    if not cands:
        cands = sorted(dem_dir.glob("**/*.dem.wgs84"))
    if not cands:
        raise FileNotFoundError("No *.dem.wgs84 in %s — run insar-get-dem first" % dem_dir)
    return cands[0]


def _isce_subprocess_env() -> dict[str, str]:
    """Environment for ISCE stripmap CLI tools (import isce, isceobj, mroipac)."""
    sw = Path.home() / "Software"
    isce_root = sw / "isce"
    if not isce_root.is_dir():
        isce2 = sw / "isce2"
        if isce2.is_dir() and not isce_root.exists():
            isce_root.symlink_to(isce2)
    isce_src = sw / "src" / "isce2"
    env = os.environ.copy()
    extra = [
        str(sw),
        str(isce_root),
        str(isce_root / "components"),
        str(isce_src / "applications"),
        str(isce_src / "contrib"),
        str(isce_src / "contrib" / "stack"),
        str(isce_src / "contrib" / "stack" / "stripmapStack"),
    ]
    env["PYTHONPATH"] = os.pathsep.join(extra + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["ISCE_HOME"] = str(isce_root)
    env["ISCE_STACK"] = str(isce_src / "contrib" / "stack")
    path = env.get("PATH", "")
    stripmap = str(isce_src / "contrib" / "stack" / "stripmapStack")
    tops = str(isce_src / "contrib" / "stack" / "topsStack")
    # stripmapStack must win over topsStack (same script names, different I/O)
    path_parts = [p for p in path.split(os.pathsep) if p and p != tops]
    path = os.pathsep.join([stripmap] + [p for p in path_parts if p != stripmap])
    apps = str(isce_root / "applications")
    if apps not in path:
        path = path + os.pathsep + apps
    env["PATH"] = path
    conda = env.get("CONDA_PREFIX") or str(Path.home() / "Software/miniforge3/envs/isce")
    conda_lib = str(Path(conda) / "lib")
    if Path(conda_lib).is_dir():
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join([conda_lib, ld]).strip(os.pathsep)
    return env


def _run(cmd: list[str], cwd: Path, log_path: Path | None = None) -> None:
    print(">>", " ".join(cmd))
    log = open(log_path, "a") if log_path else None
    try:
        subprocess.run(cmd, cwd=str(cwd), check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=_isce_subprocess_env())
    finally:
        if log:
            log.close()


def _stack_azimuth_looks(alos: dict) -> int:
    """Translate requested effective ALOS looks to stackStripMap's -a value.

    ISCE2 stripmapStack multiplies ``-a`` by 4 internally when ``-S ALOS`` is
    used. Treat the project config value as the final effective azimuth looks so
    users do not accidentally request 4x more multilooking than intended.
    """
    requested = int(alos.get("azimuth_looks", 4))
    return max(1, int(math.ceil(requested / 4.0)))


def setup_alos_stack(*, run_unpack: bool = False, run_stack_plan: bool = True) -> Path:
    """Unpack ALOS L1.0 zips and invoke stackStripMap.py to create run_files."""
    cfg = load_project_config()
    alos = get_alos_config(cfg)
    root = get_active_project_root()
    unwrap = assert_isce_unwrapping_method(cfg)

    data_dir = resolve_project_path(alos.get("data_dir", "data/sar/alos"))
    slc_dir = resolve_project_path(alos.get("slc_dir", "data/sar/alos_slc"))
    work_dir = resolve_project_path(alos.get("work_dir", "results/alos_stack"))
    dem_dir = resolve_project_path(cfg.get("paths", {}).get("dem_dir", "data/DEM"))
    configs_dir = resolve_project_path(alos.get("configs_dir", "results/configs"))
    configs_dir.mkdir(parents=True, exist_ok=True)

    slc_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = configs_dir / "alos_setup.log"

    prep_script = alos.get("prep_raw_script", "prepRawALOS.py")
    stack_script = alos.get("stack_script", "stackStripMap.py")

    # 1. Generate unpack run file
    _run([prep_script, "-i", str(data_dir), "-o", str(slc_dir)], root, log_path)

    # prepRawALOS writes run_unPackALOS in the cwd (project root), not slc_dir
    run_unpack_file = root / "run_unPackALOS"
    if not run_unpack_file.is_file():
        run_unpack_file = slc_dir / "run_unPackALOS"
    if not run_unpack_file.is_file():
        raise FileNotFoundError("Expected run_unPackALOS in %s or %s after prepRawALOS"
                                % (root, slc_dir))

    if run_unpack:
        print("Running ALOS unpack commands ...")
        for line in run_unpack_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # strip ISCE default profile hook; conda env already active
            if line.startswith("source ~/.bash_profile;"):
                line = line[len("source ~/.bash_profile;"):]
            subprocess.run(line, shell=True, cwd=str(root), check=True,
                           env=_isce_subprocess_env())

    dem = _find_dem(dem_dir)
    dem_override = alos.get("dem_file")
    if dem_override:
        dem = resolve_project_path(dem_override)
    bbox = alos.get("bbox")  # SNWE string for stackStripMap -x

    cmd = [
        stack_script,
        "-s", str(slc_dir),
        "-d", str(dem),
        "-w", str(work_dir),
        "-t", str(alos.get("time_threshold_days", 700)),
        "-b", str(alos.get("baseline_threshold_m", 1500)),
        "-a", str(_stack_azimuth_looks(alos)),
        "-r", str(alos.get("range_looks", 4)),
        "-S", "ALOS",
        "-W", alos.get("workflow", "interferogram"),
        "-u", unwrap,
        "-f", str(alos.get("filter_strength", 0.5)),
    ]
    if bbox:
        cmd.extend(["-x", bbox])

    if run_stack_plan:
        _run(cmd, root, log_path)
        configs_dir = resolve_project_path(alos.get("configs_dir", "results/configs"))
        if alos.get("skip_isce_water_mask", True):
            strip_create_water_mask_in_configs(configs_dir)

    # Write a helper script to execute run_files in order (skip *.job cluster wrappers)
    run_files = sorted(
        p for p in glob.glob(str(work_dir / "run_files" / "run_*"))
        if not p.endswith(".job")
    )
    helper = configs_dir / "run_alos_isce.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail",
             "export ISCE_HOME=\"${ISCE_HOME:-$HOME/Software/isce}\"",
             "export PYTHONPATH=\"$HOME/Software:$ISCE_HOME:$ISCE_HOME/components"
             ":$HOME/Software/src/isce2/applications:$HOME/Software/src/isce2/contrib"
             ":$HOME/Software/src/isce2/contrib/stack"
             ":$HOME/Software/src/isce2/contrib/stack/stripmapStack${PYTHONPATH:+:$PYTHONPATH}\"",
             "export PATH=\"$HOME/Software/src/isce2/contrib/stack/stripmapStack:$PATH\"",
             "cd '%s'" % work_dir]
    sync_cmd = (
        "python -c \"from pathlib import Path; "
        "from insar_workflow.workflows.alos_stripmap.alos_geom import sync_geom_isce_xml; "
        "sync_geom_isce_xml(Path('geom_reference'))\""
    )
    build_wm_cmd = (
        "python -c \"from pathlib import Path; "
        "from insar_workflow.workflows.alos_stripmap.alos_geom import build_alos_water_mask; "
        "build_alos_water_mask(Path('geom_reference'))\""
    )
    for rf in run_files:
        lines.append("echo '=== %s ==='" % os.path.basename(rf))
        lines.append("bash '%s'" % rf)
        if os.path.basename(rf) == "run_02_reference":
            lines.append("echo '=== sync geom_reference ISCE xml ==='")
            lines.append(sync_cmd)
            lines.append("echo '=== build landcover water mask ==='")
            lines.append(build_wm_cmd)
    helper.write_text("\n".join(lines) + "\n")
    helper.chmod(0o755)
    print("Wrote ISCE run helper: %s" % helper)
    print("SLC dir: %s" % slc_dir)
    print("Work dir: %s" % work_dir)
    return work_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Setup ALOS-1 ISCE2 stripmap stack")
    parser.add_argument("--unpack", action="store_true",
                        help="Run ALOS unpack after generating run_unPackALOS")
    parser.add_argument("--no-stack-plan", action="store_true",
                        help="Skip stackStripMap.py (unpack only)")
    args = parser.parse_args(argv)
    setup_alos_stack(run_unpack=args.unpack, run_stack_plan=not args.no_stack_plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
