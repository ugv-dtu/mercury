#!/usr/bin/env bash
# Run the same debug-seed episodes with FastDDS and CycloneDDS, one at a time, alternating.
# Usage: scripts/rmw_compare.sh OUT_DIR   (re-running with the same OUT_DIR skips finished runs)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT="$1"; POLICY="${POLICY:-fixed}"; read -ra SCENS <<< "${SCENS:-T1 T4 T5 T6 T7 T10}"; read -ra SEEDS <<< "${SEEDS:-0 1 2 3 4}"
mkdir -p "$OUT"; flip=0
for seed in "${SEEDS[@]}"; do for sc in "${SCENS[@]}"; do
  order=(rmw_fastrtps_cpp rmw_cyclonedds_cpp); ((flip)) && order=(rmw_cyclonedds_cpp rmw_fastrtps_cpp); flip=$((1 - flip))
  for rmw in "${order[@]}"; do
    d="$OUT/$rmw"; id="${sc}_s${seed}"; mkdir -p "$d/probe"
    [ -f "$d/$id.done" ] && continue
    # The probe starts late so the harness's shared-memory cleanup cannot touch its files.
    RMW=$rmw timeout 420 docker/sim.sh run bash -c '
      (sleep 12; exec python3 scripts/pose_probe.py "$1/probe/$2.jsonl") & p=$!
      ros2 run simulation eval_harness --policies "$3" --scenarios "$4" --seeds "$5" --fresh-sim \
        --ep-log-dir "$1/logs" --trace-dir "$1/traces" --sim-log "$1/sim.log" --out "$1/results_rmw.csv"
      rc=$?; kill $p; exit $rc' _ "$d" "$id" "$POLICY" "$sc" "$seed" > "$d/$id.console" 2>&1 < /dev/null
    rc=$?; [ $rc -eq 0 ] && touch "$d/$id.done"; echo "$(date +%T) $rmw $id exit=$rc"
  done
done; done
python3 scripts/rmw_report.py "$OUT"
