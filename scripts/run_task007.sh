#!/usr/bin/env bash
# TASK_007: SONIC planner-driven walk/run load runs (written by Cowork). bash only.
# usage: bash run_task007.sh view            -> 4 quick viewer runs at dt 5 ms (user watches)
#        bash run_task007.sh batch           -> 20 headless runs at dt 0.1 ms (4 cases x seeds 0..4)
#        TAG=r2 bash run_task007.sh one CASE SEED   -> rerun one case/seed into a new dir (e.g. after dropped records)
set -u
H=~/Desktop/Theeranon
PY=~/miniconda3/envs/g1load/bin/python
R=$H/g1-load-analysis/sonic/sonic_runner.py
X=$H/g1-load-analysis/sonic/extract_timeseries.py
G=$H/GR00T-WholeBodyControl/gear_sonic_deploy
P=$G/planner/target_vel/V2/planner_sonic.onnx
OUT=$H/g1-load-analysis/sonic_runs_planner_v2   # v2: runner writes timeseries.npz directly (direct tap)
LOG=$H/g1-load-analysis/task008_logs
mkdir -p "$OUT" "$LOG"
COMMON=(--planner-onnx "$P" --project "$H/neural-inspector-live" --release-dir "$G/policy/release"
        --scene "$G/g1/scene_29dof.xml" --mesh-fallback "$H/GR00T-WholeBodyControl/decoupled_wbc/control/robot_model/model_data/g1/meshes")
# case name -> schedule (s after playback start). 1 s idle, go at 1 s, stop command at 11 s, 4 s to settle.
declare -A SCH=(
  [walk05]="0:IDLE;1:SLOW_WALK,0.5;11:IDLE"
  [walkdef]="0:IDLE;1:WALK;11:IDLE"
  [run15]="0:IDLE;1:RUN,1.5;11:IDLE"
  [run20]="0:IDLE;1:RUN,2.0;11:IDLE"
)
CASES=(walk05 walkdef run15 run20)

run_one () {  # case seed dt extra...
  local c=$1 s=$2 dt=$3; shift 3
  local name=p_${c}${TAG:+_$TAG}
  local st=$(date +%s)
  timeout 1800 "$PY" -B "$R" --reference "planner:${SCH[$c]}" --duration 15 --name "$name" --out "$OUT" \
      --dt "$dt" --seed "$s" "${COMMON[@]}" "$@" > "$LOG/${name}_dt${dt}_s${s}.log" 2>&1
  local e=$?
  echo "$c seed=$s dt=$dt EXIT=$e wall=$(( $(date +%s)-st ))s" | tee -a "$LOG/summary.txt"
  return $e
}

case "${1:-}" in
  view)
    for c in "${CASES[@]}"; do run_one "$c" 0 0.005 --viewer --seconds 15; done ;;
  batch)
    for c in "${CASES[@]}"; do
      for s in 0 1 2 3 4; do
        d="$OUT/sonic_p_${c}_dt100us_s${s}"
        if [ -f "$d/timeseries.npz" ]; then echo "skip $d"; continue; fi
        run_one "$c" "$s" 0.0001
        "$PY" - "$d" <<'EOF' | tee -a "$LOG/summary.txt"
import json, sys
import numpy as np
d = json.load(open(sys.argv[1] + '/runner_summary.json'))
z = np.load(sys.argv[1] + '/timeseries.npz')
n_exp = d['recorder_produced']['physics/joints']
print('  fell=%s fell_at=%s zmin=%.3f direct_samples=%d/%d recorder_drop=%s anchor_max=%.1f' % (d['fell'], d['fell_at_s_sim'],
      d['pelvis_z_min'], len(z['t_ns']), n_exp, d['missing_sequence_ranges'], d.get('anchor_ori_err_deg_max', float('nan'))))
EOF
      done
    done ;;
  one)
    run_one "$2" "$3" 0.0001 ;;
  *) echo "usage: $0 view|batch|one CASE SEED"; exit 2 ;;
esac
