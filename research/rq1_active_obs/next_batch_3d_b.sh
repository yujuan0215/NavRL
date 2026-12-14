#!/usr/bin/env bash
# Batch 3D-B v2 (PLAN_3D.md section 6): flight corridor z in [0.9, 1.5] so the mover cubes cannot be overflown
# (altitude-hold command filter alt_filter(), same rule as the Isaac adapter), and the policy sees exactly the
# shared benchmark packet (sensor="shared": forward depth fan incl. movers, ray-qualified slots, no 360 deg LiDAR),
# so the _fix checkpoints can be evaluated in Isaac warehouse_single through the adapter.
#   s3p_*   : canonical benchmark sensor, 160 deg (-80..80 every 10 deg x 4 elevations)   <- main setting
#   s3p90_* : named FOV variant, 90 deg (-45..45 every 10 deg, as benchmark/config/sensor/rq1_fov90.yaml)
#   lane_trig : drone-triggered corner traffic (2D batch E scene)   5 + 5 seeds per FOV
#   cross     : benchmark junction crossers only                    3 + 3 seeds per FOV
#   canon     : all five benchmark movers (160 deg only)            3 + 3 seeds
# Rule baselines first; evaluation: 2048 paired episodes, own task reward, no_look counterfactual.
cd "$(dirname "$0")"
PY=${PY:-~/miniforge3/bin/python}
mkdir -p logs_3d_b runs_3d_b
st() { echo "$(date '+%F %T') $*" >> logs_3d_b/STATUS; }
# resumable: rule baselines are skipped when all 25 rows exist; finished runs (policy.pt present) are not retrained
if [ "$(cat results_rules_3d_b.jsonl 2>/dev/null | wc -l)" -ge 25 ]; then st "rule baselines kept"; else
st "rule baselines start"
rm -f results_rules_3d_b.jsonl
for sc in s3p_lane_trig s3p90_lane_trig; do
  $PY rules_shared.py $sc react_mem,wait2,peek,sham_fwd,oracle results_rules_3d_b.jsonl '{"look_yaw": 0.7, "planner": "stop"}' >> logs_3d_b/rules.log 2>&1
done
for sc in s3p_cross s3p90_cross s3p_canon; do
  $PY rules_shared.py $sc react_mem,wait2,peek,sham_fwd,oracle results_rules_3d_b.jsonl '{"look_yaw": 0.7, "planner": "dwa"}' >> logs_3d_b/rules.log 2>&1
done
st "rule baselines done"
fi
: > queue_3d_b.txt
q() { for s in $(seq 0 $(($2 - 1))); do [ -f runs_3d_b/$1_s$s/policy.pt ] || echo "train.py $1 $s runs_3d_b" >> queue_3d_b.txt; done; }
q s3p_lane_trig 5; q s3p_lane_trig_fix 5
q s3p90_lane_trig 5; q s3p90_lane_trig_fix 5
q s3p_cross 3; q s3p_cross_fix 3
q s3p90_cross 3; q s3p90_cross_fix 3
q s3p_canon 3; q s3p_canon_fix 3
st "batch 3D-B start ($(wc -l < queue_3d_b.txt) runs to train, PAR=${PAR:-6})"
cat queue_3d_b.txt | xargs -P ${PAR:-6} -L 1 sh -c "$PY \$0 --cond \$1 --seed \$2 --out \$3 > logs_3d_b/\$1_s\$2.log 2>&1"
st "batch 3D-B training done"
$PY eval_shared.py "runs_3d_b/*/policy.pt" results_3d_b.jsonl '{}' > logs_3d_b/eval.log 2>&1
st "batch 3D-B eval done"
$PY eval_shared.py "runs_3d_b/*/policy.pt" results_3d_b_nolook.jsonl '{"no_look": true}' >> logs_3d_b/eval.log 2>&1
st "ALLDONE"
