#!/usr/bin/env bash
# RQ1 7.20 (main line h240, scenario S1 warehouse_single; seeds = training seeds).
#
#   bash run_720.sh          # resumable: skips finished steps, sets interrupted ones aside, never overwrites
#
# All outputs in runs_final/ (older runs/, runs_best/ models are only read). "Final setting" = rq1_train rstp
# (random start + timeout penalty -10), can turn (rq1_yaw, yaw lead 0.3, head_unlock (100, 200)), N = 512, no safety
# filter in training (= 7.18 c). Every evaluation: 200 held-out seeds (+ no_look) without and with the full filter
# (nf / fs); at k = 1.0 also the 12 shared seeds and the shared mission runner.
# 0. Control, evaluation only: the 7.18 c models at k = 0.75 / 1.0 / 1.25 / 1.5 / 2.0, with per-decision box
#    visibility (--vis-diag) for the box-collision analysis      c718_<k>_<nf|fs>_s<seed>_eval, c718_k100_*_shared
# 1. Random box speed (rq1_speed krand), 2400 iterations, seeds 0-2       s1_yaw_h240_rstp_krand_s<seed>
#    checkpoints it1600 (policy_it1600.pt) and it2400 (policy.pt), each at the five k  <run>_<it>_<k>_<nf|fs>_eval
# 2. Convergence (rq1_ppo anneal: lr 3e-4 -> 3e-5, entropy 0.01 -> 0.001 over iterations 800-1599), k = 1,
#    1600 iterations, seeds 0-2                                            s1_yaw_h240_rstp_anneal_s<seed>
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs_final"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
export RQ1_OUT_ROOT="$RUNS"
mkdir -p "$LOGS"
lock="$RUNS/.running_720"
echo $$ > "$lock"; trap 'rm -f "$lock"' EXIT
say() { echo "[$(date '+%F %T')] $*"; }
KS="k075 k100 k125 k150 k200"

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

evalset() {     # evalset PREFIX CHECKPOINT [extra eval flags]: five k x (nf, fs), runner at k = 1.0
    local pre=$1 c=$2; shift 2
    local k f fl seeds
    for k in $KS; do for f in nf fs; do
        fl=""; [[ $f == fs ]] && fl="--full-safety"
        seeds=heldout; [[ $k == k100 ]] && seeds=shared,heldout
        step "${pre}_${k}_${f}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds "$seeds" --no-look-too \
            --speed "$k" $fl "$@" || return 1
    done; done
    step "${pre}_k100_nf_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --speed k100 || return 1
    step "${pre}_k100_fs_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --speed k100 --full-safety || return 1
}

# ---- 0. control: 7.18 c models (checkpoints read from runs_best/)
for s in 0 1 2; do
    ( export RQ1_INPUTS="$HERE/runs_best"
      evalset "c718_s$s" "/inputs/s1_yaw_h240_rstp_nofilter_s$s/s1_yaw_h240_rstp_s$s/policy.pt" --vis-diag ) || exit 1
done
say "7.18 c control evaluations complete; training queue"

train() {       # train NAME ITERS TRAINARGS...
    local name=$1 iters=$2; shift 2
    step "$name" "$name/policy.pt" train_s1.py train --action rq1_yaw --num-envs 512 --iters "$iters" --save-every 100 \
        --obsheight h240 --train rstp --safety none "$@" || exit 1
}

# ---- 1. random box speed, 2400 iterations
for s in 0 1 2; do
    n="s1_yaw_h240_rstp_krand_s$s"
    train "$n" 2400 --speed krand --seed "$s"
    evalset "${n}_it1600" "/inputs/$n/$n/policy_it1600.pt" || exit 1
    evalset "${n}_it2400" "/inputs/$n/$n/policy.pt" || exit 1
done

# ---- 2. convergence: lr / entropy annealing over iterations 800-1599, k = 1
for s in 0 1 2; do
    n="s1_yaw_h240_rstp_anneal_s$s"
    train "$n" 1600 --ppo anneal --seed "$s"
    c="/inputs/$n/$n/policy.pt"
    step "${n}_k100_nf_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --no-look-too \
        --speed k100 || exit 1
    step "${n}_k100_fs_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --no-look-too \
        --speed k100 --full-safety || exit 1
    step "${n}_k100_nf_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --speed k100 || exit 1
    step "${n}_k100_fs_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --speed k100 --full-safety || exit 1
done
say "queue 720 complete"
