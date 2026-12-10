#!/bin/bash
# The ONE command of the group kit. Run it from your ConsistCompose folder (on a cluster: on the login node).
#   bash group_kit/submit.sh preflight      checks paths and envs (no job, a few seconds)
#   bash group_kit/submit.sh check          setup check job (~15 min). Must PASS before any run.
#   bash group_kit/submit.sh run 3          one run from runs.tsv (~3 h). Several: run 3 4
#   bash group_kit/submit.sh best 300       the best-λ runs on 100, 300 or 800 images (baseline, neg_cfg,
#                                           neg_guidance λ 1.6, extra_suppression λ 1.6)
#   bash group_kit/submit.sh list           the runs in runs.tsv
KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$KIT_DIR/config.sh"
MODE="${1:-}"; shift || true
ERR=0
fail() { echo "  PROBLEM: $1"; ERR=1; }

sbatch_id() {   # submit and print only the job id (some clusters print plugin messages too)
  local out; out=$(sbatch --parsable "$@" 2>&1) || { echo "$out" >&2; return 1; }
  echo "$out" | grep -oE '^[0-9]+' | tail -1
}

queued() {   # is a kit job with this name waiting or running?
  if [ "$RUNNER" = slurm ]; then squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -qx "$1"
  else pgrep -f "group_kit/job.sh .* $2\$" >/dev/null 2>&1; fi
}

start_job() {   # $1 job name, $2 time, $3.. job.sh arguments after KIT_DIR. Prints "id|log".
  local name="$1" time="$2"; shift 2
  if [ "$RUNNER" = slurm ]; then
    local j; j=$(sbatch_id $SBATCH_FLAGS -t "$time" -J "$name" -o "$LOG_DIR/$name-%j.out" "$KIT_DIR/job.sh" "$KIT_DIR" "$@") || return 1
    [ -n "$j" ] || return 1
    echo "$j|$LOG_DIR/$name-$j.out"
  else
    local log="$LOG_DIR/$name-$(date +%Y%m%d-%H%M%S).out"
    nohup bash "$KIT_DIR/job.sh" "$KIT_DIR" "$@" > "$log" 2>&1 &
    echo "pid $!|$log"
  fi
}

preflight() {
  echo "Preflight (config: $KIT_DIR/config.sh, runner: $RUNNER)"
  [ -n "$S" ] && [ -d "$S" ] || fail "folder S='$S' not found. Set S in config.sh (a scratch/work folder with space)."
  [ -d "$REPO/consist_compose" ] || fail "REPO='$REPO' has no consist_compose/ folder. Set REPO in config.sh."
  [ -f "$COCO_PATH" ] || fail "missing $COCO_PATH (ConsistCompose eval data)"
  [ -f "$REPO/eval/MIG_Bench/coco_position_benchmark.py" ] || fail "missing eval/MIG_Bench/coco_position_benchmark.py (MIG-Bench scorer): see README, Requirements"
  [ -f "$REPO/eval/MIG_Bench/groundingdino_swint_ogc.pth" ] || fail "missing eval/MIG_Bench/groundingdino_swint_ogc.pth (GroundingDINO weights): see README, Requirements"
  [ -f "$REPO/eval/MIG_Bench/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py" ] || fail "missing eval/MIG_Bench/GroundingDINO/ (GroundingDINO code): see README, Requirements"
  [ -n "$CONDA_ACTIVATE" ] && [ -f "$CONDA_ACTIVATE" ] || fail "conda activate script not found. Set CONDA_ACTIVATE in config.sh."
  if [ -n "$CONDA_ACTIVATE" ] && [ -f "$CONDA_ACTIVATE" ]; then
    ENVS="$(cd "$(dirname "$CONDA_ACTIVATE")/.." && pwd)/envs"
    [ -d "$ENVS/$GEN_ENV" ] || fail "conda env '$GEN_ENV' (GEN_ENV, generation) not found in $ENVS. Set GEN_ENV in config.sh."
    [ -d "$ENVS/$EVAL_ENV" ] || fail "conda env '$EVAL_ENV' (EVAL_ENV, GroundingDINO / MIG-Bench) not found in $ENVS. Set EVAL_ENV in config.sh."
  fi
  [ -d "$HF_HOME_DIR/hub/models--sensenova--ConsistCompose-BAGEL-7B-MoT" ] || fail "model weights not found in HF_HOME_DIR='$HF_HOME_DIR'. Set HF_HOME_DIR in config.sh."
  [ -f "$IDS_FILE" ] || fail "missing $IDS_FILE (Ita: run prepare_kit.sh)"
  [ -f "$SUB300_FILE" ] || fail "missing $SUB300_FILE (Ita: run prepare_kit.sh)"
  [ -f "$KIT_DIR/ref_code/consist_compose/__init__.py" ] || fail "missing group_kit/ref_code/ (the bundled ConsistCompose code; Ita: run prepare_kit.sh)"
  ls "$KIT_DIR"/reference/check_image/baseline_bagel_*.jpg >/dev/null 2>&1 && [ -f "$KIT_DIR/reference/check_image/setup.json" ] \
    || fail "missing reference check files (Ita: run prepare_kit.sh)"
  mkdir -p "$LOG_DIR" 2>/dev/null && [ -w "$LOG_DIR" ] || fail "cannot write to $LOG_DIR"
  if [ "$RUNNER" = slurm ]; then command -v sbatch >/dev/null || fail "RUNNER=slurm but sbatch not found"
  else command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || fail "RUNNER=local but no GPU found on this machine (nvidia-smi)"; fi
  if [ $ERR -eq 0 ]; then echo "PREFLIGHT: OK"; else echo "PREFLIGHT: FAIL (fix the problems above, then run it again)"; fi
  return $ERR
}

submit_run() {   # $1 run number
  local N="$1" LINE NAME R
  LINE=$(awk -F'\t' -v n="$N" 'NR>1 && $1==n' "$KIT_DIR/runs.tsv")
  [ -n "$LINE" ] || { echo "run $N: not in runs.tsv (see: bash group_kit/submit.sh list)"; return; }
  NAME=$(echo "$LINE" | cut -f4)
  [ -f "$OUT_ROOT/$NAME/DONE" ] && { echo "run $N ($NAME): already DONE, not submitted"; return; }
  queued "kit-run$N" "run $N" && { echo "run $N ($NAME): already waiting or running, not submitted"; return; }
  if [ "$RUNNER" = local ]; then   # one GPU machine: runs go into one queue, one after another
    LOCAL_QUEUE+=("$N"); echo "run $N ($NAME): queued (runs one after another on this machine)"; return
  fi
  local T; T=$(time_for "$NAME")
  R=$(start_job "kit-run$N" "$T" run "$N") || { echo "run $N: could not start the job"; return; }
  echo "run $N ($NAME): started (${R%%|*}). Log: ${R#*|}"
}

start_local_queue() {   # RUNNER=local: run the queued runs one after another in the background
  [ ${#LOCAL_QUEUE[@]} -gt 0 ] || return
  local log="$LOG_DIR/local-queue-$(date +%Y%m%d-%H%M%S).out"
  nohup bash -c 'k="$1"; shift; for n in "$@"; do bash "$k/job.sh" "$k" run "$n"; done' _ "$KIT_DIR" "${LOCAL_QUEUE[@]}" > "$log" 2>&1 &
  echo "local queue started (pid $!): runs ${LOCAL_QUEUE[*]}. Log: $log"
}
LOCAL_QUEUE=()

case "$MODE" in
  preflight) preflight; exit $? ;;
  list) awk -F'\t' '{printf "%-4s %-18s %-6s %-36s %-5s %s\n",$1,$2,$3,$4,$5,$6}' "$KIT_DIR/runs.tsv"; exit 0 ;;
  check)
    preflight || exit 1
    R=$(start_job kit-check "$CHECK_TIME" check) || { echo "could not start the check job"; exit 1; }
    echo "Setup check started (${R%%|*}). Log: ${R#*|}"
    echo "When it ends:  tail -5 ${R#*|}   (last line must start with: SETUP CHECK: PASS)" ;;
  best)
    case "${1:-}" in 100) set -- $BEST_100;; 300) set -- $BEST_300;; 800) set -- $BEST_800;;
      *) echo "usage: bash group_kit/submit.sh best 100|300|800"; exit 1;; esac
    echo "best-λ runs: $*"
    exec bash "$0" run "$@" ;;
  run)
    [ $# -ge 1 ] || { echo "usage: bash group_kit/submit.sh run <number> [number ...]"; exit 1; }
    preflight || exit 1
    [ -f "$OUT_ROOT/SETUP_PASSED" ] || { echo "STOP: the setup check has not passed yet. Run: bash group_kit/submit.sh check"; exit 1; }
    if [ "$(cat "$OUT_ROOT/SETUP_PASSED")" = "UNPAIRED" ]; then
      echo "Your setup check said UNPAIRED: your own baseline (run 0) is needed, so it is added."
      submit_run 0
    fi
    for N in "$@"; do submit_run "$N"; done
    start_local_queue
    echo "See progress any time:  bash group_kit/status.sh" ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
