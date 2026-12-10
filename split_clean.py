"""
FOR ITA: does neg_guidance / neg_cfg behave differently when its C boxes are clean? (no GPU, seconds)
    python group_kit/split_clean.py
Splits the 100 images into "clean" (every C box has IoU <= 0.1 with every requested box) and "not clean"
(at least one C box overlaps a requested box), then gives the paired change in extras per image vs the
baseline for each group, with a 95% bootstrap interval (2000 resamples, fixed seed).
Hypothesis: if C boxes that overlap the requested objects hurt, the change is better (lower) on clean images.
"""
import csv
import json
import os
import random
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
from suppression import parse_boxes, _iou  # noqa: E402

S = os.environ.get("S") or "/work/scratch/kurse/kurs00110/im29rira"
alt = os.path.join(S, "supp_neg_guidance_lam1.6_sub100", "alt_prompts.jsonl")
clean, seen = {}, set()
for line in open(alt):
    r = json.loads(line)
    if r["id"] in seen:
        continue
    seen.add(r["id"])
    req = [b for _, _, b in parse_boxes(r["prompt"])]
    got = [b for _, _, b in parse_boxes(r["alt_prompt"] or "")]
    clean[r["id"]] = max((_iou(g, q) for g in got for q in req), default=0.0) <= 0.1 + 1e-6


def extras(folder):
    p = os.path.join(folder, "per_image.csv")
    return {r["id"]: int(r["extra_inside"]) + int(r["extra_outside"]) for r in csv.DictReader(open(p))}


def boot(v, reps=2000, seed=0):
    rng, n = random.Random(seed), len(v)
    m = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps) - 1]


base = extras(os.path.join(S, "extras_baseline_sub100"))
runs = [("neg_cfg", os.path.join(S, "extras_neg_cfg_sub100")),
        ("neg_guidance 1.6", os.path.join(S, "extras_neg_guidance_lam1.6_sub100"))]
for lam in ("0.4", "0.8", "1.2", "2.4", "3.2"):
    runs.append((f"neg_guidance {lam}", os.path.join(S, "group_kit_runs", f"neg_guidance_lam{lam}_sub100", "extras")))
runs.append(("extra_supp 1.6 (control)", os.path.join(S, "group_kit_runs", "extra_suppression_lam1.6_sub100", "extras")))

nc = sum(clean.values())
print(f"clean images: {nc}, not clean: {len(clean) - nc}   (change = run - baseline extras/img; lower = better)")
print(f"{'run':26s} {'clean: change':>14s} {'95% interval':>17s}   {'not clean: change':>18s} {'95% interval':>17s}")
for name, folder in runs:
    if not os.path.exists(os.path.join(folder, "per_image.csv")):
        print(f"{name:26s} (missing)")
        continue
    e = extras(folder)
    out = []
    for want in (True, False):
        d = [e[i] - base[i] for i in clean if clean[i] == want and i in e and i in base]
        lo, hi = boot(d)
        out.append(f"{sum(d) / len(d):+14.3f} [{lo:+6.3f}, {hi:+6.3f}]")
    print(f"{name:26s} {out[0]}   {out[1]:>36s}")
print("extra_supp has no C boxes: its row shows how much the two groups differ by chance.")
