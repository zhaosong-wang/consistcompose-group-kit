"""
FOR ITA: why are many C prompts (neg_guidance / neg_cfg) not "clean"? (no GPU, seconds)
    python group_kit/check_cboxes.py [alt_prompts.jsonl]
Default file: $S/supp_neg_guidance_lam1.6_sub100/alt_prompts.jsonl (the C boxes are the same for every λ).

C = every requested box moved to a random place with the same size, with IoU <= 0.1 to all requested boxes
(and to the C boxes placed before it). If no such place is found in 200 tries, the place with the smallest
overlap is used ("fallback"). This script measures how often that happens and how big the overlap then is.
"""
import json
import os
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
from suppression import parse_boxes, _iou  # noqa: E402

S = os.environ.get("S") or os.environ.get("HPC_SCRATCH") or "/work/scratch/kurse/kurs00110/im29rira"
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S, "supp_neg_guidance_lam1.6_sub100", "alt_prompts.jsonl")
rows, seen = [], set()
for line in open(path):
    r = json.loads(line)
    if r["id"] in seen:
        continue
    seen.add(r["id"])
    req = [b for _, _, b in parse_boxes(r["prompt"])]
    got = [b for _, _, b in parse_boxes(r["alt_prompt"] or "")]
    area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in req)
    worst = max((_iou(g, q) for g in got for q in req), default=0.0)
    own = max((_iou(g, q) for g, q in zip(got, req)), default=0.0)        # C box vs the box it was moved from
    big = max(((b[2] - b[0]) * (b[3] - b[1]) for b in req), default=0.0)
    rows.append(dict(id=r["id"], n=len(req), area=area, big=big, worst=worst, own=own))

n = len(rows)
clean = [r for r in rows if r["worst"] <= 0.1 + 1e-6]
print(f"{path}\n{n} images; C boxes clean (all IoU <= 0.1 with the requested boxes): {len(clean)} ({100 * len(clean) / n:.0f}%)")
print("\nWorst IoU of a C box with a requested box:")
for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01)):
    k = sum(lo < r["worst"] <= hi if lo else r["worst"] <= hi for r in rows)
    print(f"  {lo:.1f}-{min(hi, 1):.1f}: {k:3d} images")
print(f"\nC box overlaps the box of the SAME object it was moved from (IoU > 0.3): "
      f"{sum(r['own'] > 0.3 for r in rows)} images")
print("\nBy number of requested boxes:            by total box area (share of the image):")
for k in sorted({r["n"] for r in rows}):
    g = [r for r in rows if r["n"] == k]
    print(f"  {k} boxes: {sum(r['worst'] <= 0.1 + 1e-6 for r in g):3d} of {len(g):3d} clean", end="")
    print()
for lo, hi in ((0, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 9)):
    g = [r for r in rows if lo <= r["area"] < hi]
    if g:
        print(f"  area {lo:.1f}-{hi if hi < 9 else 'more':}: {sum(r['worst'] <= 0.1 + 1e-6 for r in g):3d} of {len(g):3d} clean")
print("\nWorst 5 (id, boxes, total area, worst IoU, IoU with own box):")
for r in sorted(rows, key=lambda r: -r["worst"])[:5]:
    print(f"  {r['id']:>5s}  {r['n']}  {r['area']:.2f}  {r['worst']:.2f}  {r['own']:.2f}")
