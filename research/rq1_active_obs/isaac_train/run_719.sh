#!/usr/bin/env bash
# RQ1 7.19 (scenario S1 warehouse_single only; seeds = training seeds).
#
#   bash run_719.sh          # resumable: skips finished steps, sets interrupted ones aside, never overwrites
#
# All outputs in runs_final/ (older runs/ and runs_best/ models are only read).
# 0. Evaluation only: the 7.18 b models (h240, trained at k = 1.5) at k = 1.0 and 2.0, full filter, for the
#    seed-by-seed comparison with the TTC pilot:  b718_kXXX_<model>_eval / _shared   (reads runs_best/)
# 1. "Final setting" = 7.17 best setting without the safety filter in training: rq1_train rstp (random start +
#    timeout penalty -10), can turn (rq1_yaw, yaw lead 0.3, head_unlock (100, 200)), N = 512, 1600 iterations.
#    S1 original boxes (0.44 m, original speed: h044, k100), seeds 0-2:   s1_yaw_h044_rstp_s{0,1,2}
#    evaluated without the filter (_eval, _shared) and with the full filter (_fs_eval, _fs_shared).
# 2. TTC penalty pilot: exactly 7.18 b (h240, k = 1.5, rstp, full filter in training and evaluation) plus the
#    s1_ttc penalty (rq1_train rstpttc), seeds 0-2:                   s1_yaw_h240_rstpttc_safe_k150_s{0,1,2}
#    evaluated at k = 1.5 (_eval, _shared), and at k = 1.0 / 2.0 (_k100_*, _k200_*), full filter.
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs_final"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
export RQ1_OUT_ROOT="$RUNS"
mkdir -p "$LOGS"
lock="$RUNS/.running_719"
echo $$ > "$lock"; trap 'rm -f "$lock"' EXIT
say() { echo "[$(date '+%F %T')] $*"; }

step() {        # step OUTNAME DONEFILE SCRIPT MODE args...
    local out=$1 done=$2; shift 2
    if [[ -f "$RUNS/$out/$done" ]]; then say "skip $out (has $done)"; return 0; fi
    if [[ -e "$RUNS/$out" ]]; then
        mkdir -p "$ASIDE"; local dst="$ASIDE/final_$out.$(date +%Y%m%d-%H%M%S)"
        say "incomplete $out -> $dst"; mv "$RUNS/$out" "$dst"
    fi
    say "start $out"
    bash "$HERE/run_train.sh" "$out" "$@" > "$LOGS/$out.out" 2>&1
    local rc=$?
    if [[ $rc -ne 0 || ! -f "$RUNS/$out/$done" ]]; then say "FAILED $out (exit $rc); see $LOGS/$out.out"; return 1; fi
    say "done $out"
}

# ---- 0. 7.18 b models at k = 1.0 / 2.0 (evaluation only, checkpoints read from runs_best/)
for k in k100 k200; do for s in 0 1 2; do
    m="s1_yaw_h240_rstp_safe_k150_s$s"; c="/inputs/$m/$m/policy.pt"
    ( export RQ1_INPUTS="$HERE/runs_best"
      step "b718_${k}_${m}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --speed "$k" \
          --full-safety && \
      step "b718_${k}_${m}_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --speed "$k" --full-safety
    ) || exit 1
done; done
say "7.18 b evaluations complete; training queue"

run() {         # run NAME EVALFLAGS -- TRAINARGS...   (NAME = the inner cond_s<seed> directory too)
    local name=$1 ev=$2; shift 3
    step "$name" "$name/policy.pt" train_s1.py train --action rq1_yaw --num-envs 512 --iters 1600 --save-every 100 "$@" \
        || exit 1
    local c="/inputs/$name/$name/policy.pt"
    step "${name}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --no-look-too $ev || exit 1
    step "${name}_shared" summary.json run_s1_shared.py eval --checkpoint "$c" $ev || exit 1
}

# ---- 1. final setting, S1 original boxes (h044), no filter in training
for s in 0 1 2; do
    n="s1_yaw_h044_rstp_s$s"
    run "$n" "" -- --obsheight h044 --train rstp --safety none --seed "$s"
    c="/inputs/$n/$n/policy.pt"
    step "${n}_fs_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --no-look-too \
        --full-safety || exit 1
    step "${n}_fs_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --full-safety || exit 1
done

# ---- 2. TTC penalty pilot (7.18 b + s1_ttc)
for s in 0 1 2; do
    n="s1_yaw_h240_rstpttc_safe_k150_s$s"
    run "$n" --full-safety -- --obsheight h240 --train rstpttc --safety full --speed k150 --seed "$s"
    c="/inputs/$n/$n/policy.pt"
    for k in k100 k200; do
        step "${n}_${k}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --speed "$k" \
            --full-safety || exit 1
        step "${n}_${k}_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --speed "$k" --full-safety || exit 1
    done
done
say "queue 719 complete"
