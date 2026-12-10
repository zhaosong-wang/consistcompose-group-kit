#!/bin/bash
# GPU job of the group kit. Do not start this directly: use  bash group_kit/submit.sh run <number>  or  check.
#   run <number>: generate the 100 images -> count extras (counter v7.3) -> MIG-Bench score (mIoU, AP)
#   check:        tests (no GPU) -> setup + 2 reference images vs Ita's -> counter + scorer on 1 image
set -o pipefail
KIT_DIR="$1"; MODE="$2"; ARG="${3:-}"
source "$KIT_DIR/config.sh"

use_env() {   # activate a conda env (and the CUDA module, if one is set)
  source "$CONDA_ACTIVATE" "$1" || { echo "ERROR: cannot activate conda env '$1' (see config.sh)"; exit 1; }
  if [ -n "$CUDA_MODULE" ]; then module load "$CUDA_MODULE" 2>/dev/null || echo "WARNING: module $CUDA_MODULE not loaded"; fi
  export HF_HOME="$HF_HOME_DIR" HF_HUB_OFFLINE="$HF_OFFLINE" TQDM_DISABLE=1 PYTHONPATH="$KIT/ref_code:$REPO:${PYTHONPATH:-}"   # kit code first
}

count_and_score() {   # $1 = run folder (with images/), $2 = ids file
  use_env "$EVAL_ENV"
  cd "$REPO/eval/MIG_Bench" || exit 1
  echo "=== count extras (counter v7.3, --detect per_type, same as Ita's runs)"
  python "$KIT/count_extras.py" --coco_path ../data/coco_position.jsonl --gen_dir "$1/images/" \
      --out_dir "$1/extras/" --ids_file "$2" --detect per_type || { echo "ERROR: counter failed"; exit 1; }
  echo "=== MIG-Bench score (official scorer, not changed)"
  ls "$1/images" | sort > "$1/.files_before"
  python coco_position_benchmark.py --coco_path ../data/coco_position.jsonl --gen_dir "$1/images/" \
      --out_json "$1/score.json" || { echo "ERROR: MIG-Bench scorer failed"; exit 1; }
  # keep images/ clean: anything the scorer wrote there goes to score_files/
  NEW=$(ls "$1/images" | sort | comm -13 "$1/.files_before" -)
  if [ -n "$NEW" ]; then
    mkdir -p "$1/score_files"
    echo "$NEW" | while read -r f; do mv "$1/images/$f" "$1/score_files/"; done
    echo "note: moved $(echo "$NEW" | wc -l) files that the scorer wrote into images/ to score_files/"
  fi
  rm -f "$1/.files_before"
}

n_images() { ls "$1" 2>/dev/null | grep -cE '^bagel_[^_]+\.jpg$'; }

if [ "$MODE" = "check" ]; then
  RUN_DIR="$OUT_ROOT/_setup_check"
  rm -rf "$RUN_DIR" "$OUT_ROOT/SETUP_PASSED"; mkdir -p "$RUN_DIR"
  REF=$(ls "$KIT"/reference/check_image/baseline_bagel_*.jpg | head -1)
  REF_ID=$(basename "$REF" .jpg); REF_ID=${REF_ID#baseline_bagel_}
  echo "=== 1/3 tests (no GPU)"
  use_env "$EVAL_ENV"
  python "$KIT/test_kit.py" --coco "$COCO_PATH" || { echo "SETUP CHECK: FAIL (tests)"; exit 1; }
  echo "=== 2/3 your setup vs Ita's: model settings, weights, code, and 2 images (id $REF_ID)"
  use_env "$GEN_ENV"
  cd "$REPO" || exit 1
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
  python "$KIT/generate.py" --coco_path "$COCO_PATH" --run_dir "$RUN_DIR" --ids_file "$IDS_FILE" \
      --check_dir "$KIT/reference/check_image" --repo "$KIT/ref_code" | tee "$RUN_DIR/check_image.txt" \
      || { echo "SETUP CHECK: FAIL (generation crashed, see above)"; exit 1; }
  VERDICT=$(grep -oE 'CHECK RESULT: [A-Z]+' "$RUN_DIR/check_image.txt" | awk '{print $3}')
  [ -n "$VERDICT" ] || { echo "SETUP CHECK: FAIL (no check result)"; exit 1; }
  [ "$VERDICT" = "FAIL" ] && { echo "SETUP CHECK: FAIL (see CHECK RESULT above). Send this log to Ita."; exit 1; }
  echo "=== 3/3 counter + scorer on Ita's reference image"
  mkdir -p "$RUN_DIR/images"; cp "$REF" "$RUN_DIR/images/bagel_$REF_ID.jpg"
  echo "$REF_ID" > "$RUN_DIR/ids.txt"
  ( count_and_score "$RUN_DIR" "$RUN_DIR/ids.txt" ) || { echo "SETUP CHECK: FAIL (counter or scorer)"; exit 1; }
  if ! python "$KIT/test_kit.py" --compare_check "$RUN_DIR/extras/per_image.csv"; then
    if [ "$VERDICT" = "PAIRED" ]; then echo "SETUP CHECK: FAIL (same GPU numbers, but your counter differs from Ita's)"; exit 1; fi
    echo "WARNING: your counter differs a little from Ita's on this image (other GPU). Your runs are counted"
    echo "         with your own counter and compared with your own baseline, so this is OK. Tell Ita."
  fi
  echo "$VERDICT" > "$OUT_ROOT/SETUP_PASSED"
  echo "SETUP CHECK: PASS ($VERDICT)"
  [ "$VERDICT" = "UNPAIRED" ] && echo "  -> your own baseline (run 0) is added automatically when you submit your first run."
  exit 0
fi

if [ "$MODE" = "run" ]; then
  LINE=$(awk -F'\t' -v n="$ARG" 'NR>1 && $1==n' "$KIT/runs.tsv")
  [ -n "$LINE" ] || { echo "ERROR: no run $ARG in runs.tsv"; exit 1; }
  VARIANT=$(echo "$LINE" | cut -f2); LAM=$(echo "$LINE" | cut -f3); NAME=$(echo "$LINE" | cut -f4)
  RUN_DIR="$OUT_ROOT/$NAME"; mkdir -p "$RUN_DIR"
  IDS=$(ids_for "$NAME")
  [[ "$NAME" == *_sub300 && ! -f "$IDS" ]] && { echo "ERROR: missing $IDS (Ita: run prepare_kit.sh)"; exit 1; }
  if [ ! -f "$IDS" ]; then   # all 800 COCO-Position ids, made once from the data file
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('\n'.join(sorted(d, key=lambda k: (len(k), k))))" "$COCO_PATH" > "$IDS"
  fi
  echo "=== run $ARG: $NAME (variant $VARIANT, lambda $LAM, $(grep -c . "$IDS") images) -> $RUN_DIR"
  use_env "$GEN_ENV"
  cd "$REPO" || exit 1
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
  python "$KIT/generate.py" --coco_path "$COCO_PATH" --run_dir "$RUN_DIR" --ids_file "$IDS" \
      --variant "$VARIANT" --lam "$LAM" || { echo "RUN $ARG: FAIL (generation). Start it again: it continues."; exit 1; }
  N=$(n_images "$RUN_DIR/images")
  [ "$N" -eq "$(grep -c . "$IDS")" ] || { echo "RUN $ARG: FAIL (only $N images). Start it again: it continues."; exit 1; }
  ( count_and_score "$RUN_DIR" "$IDS" ) || { echo "RUN $ARG: FAIL (scoring). Start it again: images are kept."; exit 1; }
  date > "$RUN_DIR/DONE"
  echo "RUN $ARG: DONE ($NAME)"
  exit 0
fi
echo "ERROR: unknown mode $MODE"; exit 1
