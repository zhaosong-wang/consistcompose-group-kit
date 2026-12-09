#!/bin/bash
# Pack your results for Ita (small text files, no images):  bash group_kit/collect.sh
# With the counter pictures (for before / after images, bigger):  bash group_kit/collect.sh --pictures
# Without the copy in your ConsistCompose folder:                  add --no-home
KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$KIT_DIR/config.sh"
cd "$OUT_ROOT" || { echo "no results yet ($OUT_ROOT missing)"; exit 1; }
OUT="$OUT_ROOT/results_${USER}_$(date +%Y-%m-%d_%H%M).tar.gz"
FILES=()
for D in */; do
  D=${D%/}; [ "$D" = logs ] && continue
  for f in run_config.json alt_prompts.jsonl DONE score.json check_image.txt extras/summary.json \
           extras/per_image.csv extras/per_detection.csv; do
    [ -f "$D/$f" ] && FILES+=("$D/$f")
  done
  [[ " $* " == *" --pictures "* ]] && [ -d "$D/extras/vis" ] && FILES+=("$D/extras/vis")
done
[ -f SETUP_PASSED ] && FILES+=(SETUP_PASSED)
[ -d logs ] && FILES+=(logs)
cp "$KIT_DIR/runs.tsv" "$OUT_ROOT/runs_used.tsv"; FILES+=(runs_used.tsv)
tar czf "$OUT" "${FILES[@]}" || { echo "tar failed"; exit 1; }
SIZE=$(( $(stat -c %s "$OUT") / 1024 ))
echo "Packed: $OUT (${SIZE} KB)"
if [[ " $* " == *" --no-home "* ]]; then
  echo "Download it from there (e.g. scp) and send it to Ita."
elif [ "$SIZE" -lt 5000 ] && cp "$OUT" "$REPO/" 2>/dev/null; then
  echo "A copy is also in $REPO/$(basename "$OUT"): in VS Code, right-click it -> Download, and send it to Ita."
  echo "(Delete that copy after sending: your home folder is small.)"
else
  echo "Too big for your home folder (or no space): download it from $OUT, e.g. with scp."
fi
