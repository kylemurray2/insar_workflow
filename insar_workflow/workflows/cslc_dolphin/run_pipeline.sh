#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — config-driven Dolphin pipeline launcher
#
# Reads tracks from config.yaml (dolphin.paths) and distributes them across
# available GPUs sequentially.
#
# Usage (from any project root containing config.yaml):
#   bash run_pipeline.sh                   # all tracks from config, sequentially
#   bash run_pipeline.sh T022              # single track
#   bash run_pipeline.sh T022 T058         # explicit track list
#
# Environment overrides:
#   GPU_IDS="0 1"   — space-separated GPU indices to use  (default: all nvidia-smi reports)
#   GPU_IDS="0"     — single GPU
#   GPU_IDS=""      — CPU-only (sets CUDA_VISIBLE_DEVICES="")
# =============================================================================
set -euo pipefail
if [ -z "${BASH_VERSION:-}" ]; then
    echo "Use: bash $0   (this script requires bash)" >&2; exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(pwd)"
LOG_DIR="${PROJECT_ROOT}/results/configs"
mkdir -p "${LOG_DIR}"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ---------------------------------------------------------------------------
# Discover best available GPU index (by memory)
# ---------------------------------------------------------------------------
discover_best_gpu() {
    if command -v nvidia-smi &>/dev/null; then
        # Sort GPUs by memory descending, take the index of the top one
        nvidia-smi --query-gpu=memory.total,index --format=csv,noheader,nounits 2>/dev/null | sort -nr | head -n1 | awk -F', ' '{print $2}'
    else
        echo ""   # CPU-only fallback
    fi
}

# GPU_IDS can be overridden via env, but if it has multiple GPUs (e.g. "0 1") 
# we override it to select the single best GPU since we are running sequentially.
if [[ -z "${GPU_IDS:-}" ]] || [[ "$GPU_IDS" == *" "* ]]; then
    GPU_IDS="$(discover_best_gpu)"
fi
GPU_ARR=($GPU_IDS)          # bash array; empty if CPU-only
N_GPUS=${#GPU_ARR[@]}

log "GPU_IDS     : '${GPU_IDS}'"
log "GPUs found  : ${N_GPUS}"

# ---------------------------------------------------------------------------
# Resolve track list  (argv OR config.yaml)
# ---------------------------------------------------------------------------
if [ "$#" -gt 0 ]; then
    TRACKS=("$@")
else
    # Read dolphin.paths from config.yaml; convert "22, 58, 95" → ["T022","T058","T095"]
    TRACKS=()
    raw_paths=$(python3 - <<'PYEOF'
import yaml, sys, os
cfg_path = "config.yaml"
if not os.path.isfile(cfg_path):
    sys.exit("ERROR: no config.yaml in " + os.getcwd())
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)
paths = (cfg.get("dolphin") or {}).get("paths", "")
if not paths:
    sys.exit("ERROR: dolphin.paths not set in config.yaml")
nums = [int(p.strip()) for p in str(paths).split(",") if p.strip()]
print(" ".join(f"T{n:03d}" for n in nums))
PYEOF
)
    TRACKS=($raw_paths)
fi

N_TRACKS=${#TRACKS[@]}
log "Tracks      : ${TRACKS[*]}"
log "N tracks    : ${N_TRACKS}"

if [ "${N_TRACKS}" -eq 0 ]; then
    log "ERROR: no tracks to run. Check dolphin.paths in config.yaml."; exit 1
fi

# ---------------------------------------------------------------------------
# GPU assignment helper (use first assigned GPU for all sequential runs)
# ---------------------------------------------------------------------------
gpu_for_track() {
    if [ "${N_GPUS}" -eq 0 ]; then
        echo ""         # CPU-only
    else
        echo "${GPU_ARR[0]}"
    fi
}

# ---------------------------------------------------------------------------
# Single-track runner (blocking)
# ---------------------------------------------------------------------------
run_one_track() {
    local track=$1
    local gpu=$2        # may be empty for CPU-only
    local logfile="${LOG_DIR}/dolphin_run_${track}.log"

    if [ -n "${gpu}" ]; then
        export CUDA_VISIBLE_DEVICES="${gpu}"
        log "  ${track} → GPU ${gpu}  (log: ${logfile})"
    else
        export CUDA_VISIBLE_DEVICES=""
        log "  ${track} → CPU-only   (log: ${logfile})"
    fi

    # Run sequentially, outputting to console and logfile
    python3 "${SCRIPT_DIR}/run_dolphin_track.py" "${track}" 2>&1 | tee "${logfile}"
    local rc=${PIPESTATUS[0]}
    
    if [ "${rc}" -eq 0 ]; then
        log "  ${track} ✓ DONE"
    else
        log "  ${track} ✗ FAILED (exit ${rc}) — see ${logfile}"
    fi
    return ${rc}
}

# ---------------------------------------------------------------------------
# Main dispatch (Sequential)
# ---------------------------------------------------------------------------
FAILED=()

for i in "${!TRACKS[@]}"; do
    track="${TRACKS[$i]}"
    gpu="$(gpu_for_track "${i}")"
    
    log "========================================================================="
    log "Starting track: ${track}"
    log "========================================================================="
    
    run_one_track "${track}" "${gpu}" || FAILED+=("${track}")
done

log ""
if [ "${#FAILED[@]}" -eq 0 ]; then
    log "Pipeline finished successfully.  All ${N_TRACKS} tracks complete."
else
    log "Pipeline finished with FAILURES: ${FAILED[*]}"
    log "Check logs in ${LOG_DIR}/"
    exit 1
fi
