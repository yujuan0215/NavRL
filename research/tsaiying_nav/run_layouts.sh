#!/usr/bin/env bash
# S1-heavy continuation (run_rq1_train_layouts.py): prepare flat/, check, train, evaluate. 5060 (docker) or 5070 (navrl-python).
#   bash run_layouts.sh check OUTDIR                       geometry checks in Isaac, a few minutes; must end with CHECK {...}
#   bash run_layouts.sh train OUTDIR POLICY.pt [SEED=0]    1200 iterations from POLICY.pt (heading frame, planar_yaw_g4, sym_y)
#   bash run_layouts.sh eval  OUTDIR POLICY.pt             S0-S3, S1 mirrored, 4 unseen warehouses; then layouts_summary.py
#   bash run_layouts.sh all   OUTDIR POLICY.pt [SEED=0]    check, short evaluation test, train, then eval of both policies; stops at the first failure
# BASE (default ~/tsaiying-nav-final; check, train) and EVAL_BASE (default ~/tsaiying-nav-alloc; eval, needs the allocators) each hold
# stage/ (shared checkout + rq1 configs) and flat/ (yujuan's 7.24 files). Both are only read, apart from a new folder layouts_*. OUTDIR must be new.
set -euo pipefail
CMD=${1:?check|train|eval|all}; OUT=$(readlink -m "${2:?output dir}"); HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export BASE=${BASE:-$HOME/tsaiying-nav-final} EVAL_BASE=${EVAL_BASE:-$HOME/tsaiying-nav-alloc}
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 2; }
if [ "$CMD" != check ]; then POLICY=$(readlink -f "${3:?policy.pt}"); [ -f "$POLICY" ]; fi
if [ "$CMD" = all ]; then
  mkdir -p "$OUT"; n=$(basename "$OUT"); me=$HERE/run_layouts.sh
  step() { echo "$(date -Is) $1" | tee -a "$OUT/status.txt"; }
  trap 'step "STOPPED (exit $?)"' ERR
  step check; bash "$me" check "$OUT/${n}_check" > "$OUT/check.log" 2>&1
  grep -q '"ok": true' "$OUT/${n}_check/run/check_layouts.json"
  step smoke; SMOKE=1 bash "$me" eval "$OUT/${n}_smoke" "$POLICY" > "$OUT/smoke.log" 2>&1
  [ ! -e "$OUT/${n}_smoke/failed.txt" ]
  step train; bash "$me" train "$OUT/${n}_train" "$POLICY" "${4:-0}" > "$OUT/train.log" 2>&1
  new=$(ls "$OUT/${n}_train"/run/s1_*/policy.pt)
  step eval_before; bash "$me" eval "$OUT/${n}_before" "$POLICY" > "$OUT/before.log" 2>&1 || step "eval_before FAILED"
  step eval_after; bash "$me" eval "$OUT/${n}_after" "$new" > "$OUT/after.log" 2>&1 || step "eval_after FAILED"
  step DONE; exit 0
fi
[ "$CMD" != eval ] || export BASE=$EVAL_BASE
for f in s1_env.py s1_sym.py s1_ppo.py train_s1.py train.py; do [ -f "$BASE/flat/$f" ] || { echo "missing $BASE/flat/$f" >&2; exit 2; }; done
[ "$CMD" != eval ] || [ -f "$BASE/stage/research/tsaiying_nav/random_assignment.py" ] || { echo "missing random_assignment.py in $BASE/stage" >&2; exit 2; }
# a flat/ of its own: jobs that are already running keep their files
RUN=$BASE/layouts_$(basename "$OUT"); mkdir "$RUN"; ln -s "$BASE/stage" "$RUN/stage"; cp -r "$BASE/flat" "$RUN/flat"; mkdir "$RUN/ckpt"
cp "$HERE"/{run_rq1_train_final,run_rq1_train_layouts,shelf_layouts,check_final,check_layouts,s1_frame,rq1_multi,run_rq1_multi}.py "$RUN/flat/"
export BASE=$RUN TRAINER=run_rq1_train_layouts.py
mkdir -p "$OUT"; { git -C "$HERE" log -1 --format=%H && git -C "$HERE" status --short .; } > "$OUT/commit.txt" 2>/dev/null || echo "not a git checkout" > "$OUT/commit.txt"
(cd "$RUN/flat" && sha256sum ./*.py) > "$OUT/files_sha256.txt"
case $CMD in
  check) MODE=check NUM_ENVS=${NUM_ENVS:-256} bash "$HERE/run_rq1_train_final.sh" "$OUT" 0 1;;
  train)
    cp "$POLICY" "$RUN/flat/resume.pt"; chmod a+r "$RUN/flat/resume.pt"; sha256sum "$POLICY" >> "$OUT/commit.txt"
    [ -x /usr/local/bin/navrl-python ] && RESUME=$RUN/flat/resume.pt || RESUME=/flat/resume.pt
    # entropy coefficient 0.01 -> 0.001 over the 1200 iterations (lock2400, iterations 1200-2399)
    RESUME=$RESUME RESUME_IT=1200 bash "$HERE/run_rq1_train_final.sh" "$OUT" "${4:-0}" 1200;;
  eval)
    cp "$POLICY" "$RUN/ckpt/policy.pt"; chmod a+r "$RUN/ckpt/policy.pt"; sha256sum "$POLICY" >> "$OUT/commit.txt"
    one() {  # NAME SCENE SEEDS [VAR=value ...]
      local name=$1 sc=$2 seeds=$3; shift 3
      if [ -x /usr/local/bin/navrl-python ]; then
        env "$@" NAVRL_SHARED_ROOT="$RUN/stage" RQ1_FLAT_DIR="$RUN/flat" TIMEOUT=${TIMEOUT:-7200} \
          bash "$HERE/run_rq1_multi.sh" "$OUT/$name" "$RUN/ckpt/policy.pt" "$sc" --override "evaluation.seeds=[$seeds]" > "$OUT/$name.log" 2>&1
      else
        env "$@" bash "$HERE/run_rq1_multi_docker.sh" "$OUT/$name" policy.pt "$sc" --override "evaluation.seeds=[$seeds]" > "$OUT/$name.log" 2>&1
      fi || echo "FAILED $name" | tee -a "$OUT/failed.txt"
    }
    S50=$(seq -s, 20200 20249); S12=$(seq -s, 10000 10011)
    if [ -n "${SMOKE:-}" ]; then      # one episode of everything that is new here
      one s1_mirror s1 20200 LAYOUT=mirror; one s1_h0 s1 20200 LAYOUT=h0; one warehouse12 warehouse12 10000 ALLOC=random; exit 0
    fi
    one s1 s1 "$S50"; one s1_mirror s1 "$S50" LAYOUT=mirror; one s0 s0 "$S50"
    for h in h0 h1 h2 h3; do one s1_$h s1 "$S50" LAYOUT=$h; done
    for sc in open12 warehouse12; do one $sc $sc "$S12" ALLOC=random; done
    one warehouse12_partition warehouse12 "$S12" ALLOC=partition
    python3 "$HERE/layouts_summary.py" "$OUT";;
  *) echo "unknown command $CMD" >&2; exit 2;;
esac
