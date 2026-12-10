#!/bin/bash
# Progress of all kit runs:  bash group_kit/status.sh
KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$KIT_DIR/config.sh"
TOTAL=$(grep -c . "$IDS_FILE" 2>/dev/null || echo 100)
if [ "$RUNNER" = slurm ]; then QUEUE=$(squeue -u "$USER" -h -o "%j %T" 2>/dev/null)
else QUEUE=$(pgrep -af "group_kit/job.sh" 2>/dev/null | awk '{n=$NF; m=$(NF-1); print (m=="run" ? "kit-run"n : "kit-check"), "RUNNING"}'); fi
if [ -f "$OUT_ROOT/SETUP_PASSED" ]; then
  echo "setup check: PASSED ($(cat "$OUT_ROOT/SETUP_PASSED"))"
  [ "$(cat "$OUT_ROOT/SETUP_PASSED")" = "UNPAIRED" ] && echo "  (UNPAIRED: run 0 = your own baseline is needed; submit.sh adds it)"
else
  echo "setup check: NOT PASSED$(echo "$QUEUE" | grep -q '^kit-check ' && echo ' (job waiting or running)')"
fi
printf "%-4s %-36s %-9s %-8s %-7s %-9s %s\n" run name images counted scored state "extras/img (main metric)"
awk -F'\t' 'NR>1{print $1"\t"$4}' "$KIT_DIR/runs.tsv" | while IFS=$'\t' read -r N NAME; do
  D="$OUT_ROOT/$NAME"
  TOTAL=$(case "$NAME" in *_all800) echo 800;; *_sub300) echo 300;; *) echo 100;; esac)
  IMG=$(ls "$D/images" 2>/dev/null | grep -cE '^bagel_[^_]+\.jpg$')
  CNT=$([ -f "$D/extras/summary.json" ] && echo yes || echo -)
  SCO=$([ -f "$D/score.json" ] && echo yes || echo -)
  ST=$(echo "$QUEUE" | awk -v j="kit-run$N" '$1==j{print $2}' | head -1)
  [ -z "$ST" ] && ST=$([ -f "$D/DONE" ] && echo DONE || ([ "$IMG" -gt 0 ] && echo stopped || echo -))
  M=$([ -f "$D/extras/summary.json" ] && python3 -c "import json;m=json.load(open('$D/extras/summary.json'))['main_metric'];print(m['extras_per_image'],' precision',m['precision'],' recall',m['recall'])" 2>/dev/null)
  printf "%-4s %-36s %-9s %-8s %-7s %-9s %s\n" "$N" "$NAME" "$IMG/$TOTAL" "$CNT" "$SCO" "$ST" "$M"
done
echo "stopped = images exist but no job is running: start it again with  bash group_kit/submit.sh run <number>  (it continues)"
