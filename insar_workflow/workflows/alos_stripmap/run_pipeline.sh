#!/usr/bin/env bash
# ALOS-1 stripmap stack pipeline (run from project root with config.yaml)
set -euo pipefail

ROOT="$(pwd)"
echo "=== ALOS-1 pipeline in $ROOT ==="

echo "--- 1. Search ASF ---"
python3 -m insar_workflow.workflows.alos_stripmap.search_alos

echo "--- 2. Download L1.0 ---"
python3 -m insar_workflow.workflows.alos_stripmap.download_alos

echo "--- 3. Setup ISCE stack (unpack + stackStripMap plan) ---"
python3 -m insar_workflow.workflows.alos_stripmap.setup_stack --unpack

echo "--- 4. Run ISCE stack run_files ---"
bash results/configs/run_alos_isce.sh

echo "--- 5. MintPy config ---"
python3 -m insar_workflow.workflows.alos_stripmap.prep_for_mintpy

echo "--- 6. MintPy inversion ---"
mkdir -p results/mintpy_ALOS
cd results/mintpy_ALOS
smallbaselineApp.py ../configs/mintpy_config_ALOS.txt -r -d

echo "=== ALOS-1 pipeline complete ==="
