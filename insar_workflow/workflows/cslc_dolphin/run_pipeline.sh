#!/usr/bin/env bash
set -e
if [ -z "${BASH_VERSION:-}" ]; then
    echo "Use: bash $0 ...   (this script requires bash)" >&2
    exit 1
fi

# Usage: ./run_pipeline.sh [T064 or T071]   (or no arg for both tracks)
#   No argument  = run both tracks in parallel (T064 on GPU 0, T071 on GPU 1)
#   T064 or T071 = run that track only, with CUDA_VISIBLE_DEVICES=0,1 so Dolphin
#                  sees both GPUs (multi-GPU use depends on Dolphin/worker settings).

TRACK="${1:-all}"

# Log helper
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

run_track() {
    local track=$1
    log "Running ${track} on both GPUs (0,1)..."
    CUDA_VISIBLE_DEVICES=0,1 python "${BASH_SOURCE%/*}/run_dolphin_track.py" "${track}"
    log "${track} Workflow Complete."
}

run_track_bg() {
    local track=$1
    local gpu=$2
    log "Running ${track} on GPU ${gpu} in background..."
    CUDA_VISIBLE_DEVICES=${gpu} python "${BASH_SOURCE%/*}/run_dolphin_track.py" "${track}" \
        > results/configs/dolphin_run_${track}.log 2>&1 &
}

case "$TRACK" in
    T064)
        log "Single-track mode: T064 across GPUs 0 and 1"
        run_track T064
        ;;
    T071)
        log "Single-track mode: T071 across GPUs 0 and 1"
        run_track T071
        ;;
    all)
        log "Dual-GPU mode: T064 on GPU 0, T071 on GPU 1"
        run_track_bg T064 0
        PID1=$!
        run_track_bg T071 1
        PID2=$!
        log "Waiting for both workflows..."
        wait $PID1
        wait $PID2
        ;;
    *)
        echo "Usage: $0 T064   or   $0 T071   (one track);   $0   with no args = both tracks in parallel"
        echo "  No argument = both tracks in parallel"
        exit 1
        ;;
esac

log "Pipeline Finished Successfully."
