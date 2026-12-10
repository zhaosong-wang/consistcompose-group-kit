"""
FOR ITA: are the variants doing what they should? (no GPU, about 2 min)
    python group_kit/check_variants.py            (from ~/ConsistCompose, env mig)

For every λ run on the 100 images it checks:
  1. run_config.json: the variant and λ match the run name.
  2. alt_prompts.jsonl: the C prompt (neg_guidance) has every box moved (same sizes, IoU <= 0.1 to the
     requested boxes); the D prompt (extra_suppression) has exactly 1 more box than the prompt.
  3. "Dose": how much the image changes vs the baseline image with the same seed
     (mean absolute pixel difference, and the % of pixels that change by more than 30 of 255).
     If the push works, the change should grow with λ. λ = 0 would give 0.
"""
import json
import os
import re
import sys

import numpy as np
from PIL import Image

S = os.environ.get("S") or os.environ.get("HPC_SCRATCH") or "/work/scratch/kurse/kurs00110/im29rira"
KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
from suppression import parse_boxes, _iou  # noqa: E402

BASE = os.path.join(S, "supp_baseline_sub100")
RUNS = [(os.path.join(S, "supp_neg_guidance_lam1.6_sub100"), "neg_guidance_lam1.6_sub100"),
        (os.path.join(S, "supp_extra_suppression_lam6.4_sub100"), "extra_suppression_lam6.4_sub100")]
kit_runs = os.path.join(S, "group_kit_runs")
for d in sorted(os.listdir(kit_runs)) if os.path.isdir(kit_runs) else []:
    if re.match(r"^(neg_guidance|extra_suppression)_lam[0-9.]+_sub100$", d):
        RUNS.append((os.path.join(kit_runs, d), d))
ids = [l.strip() for l in open(os.path.join(KIT, "subset_100.txt")) if l.strip()]


def img(folder, i):
    for sub in ("images", ""):
        p = os.path.join(folder, sub, f"bagel_{i}.jpg")
        if os.path.exists(p):
            return np.asarray(Image.open(p).convert("RGB"), dtype=np.int16)
    return None


rows = []
for folder, name in RUNS:
    m = re.match(r"^(neg_guidance|extra_suppression)_lam([0-9.]+)_sub100$", name)
    variant, lam = m.group(1), float(m.group(2))
    problems = []
    cfg = os.path.join(folder, "run_config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        if c.get("variant") != variant or abs(float(c.get("lam", -1)) - lam) > 1e-9:
            problems.append(f"run_config says {c.get('variant')} λ {c.get('lam')}")
    else:
        problems.append("no run_config.json")
    alt = os.path.join(folder, "alt_prompts.jsonl")
    n_alt = n_ok = 0
    if os.path.exists(alt):
        seen = set()
        for line in open(alt):
            r = json.loads(line)
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            n_alt += 1
            req = [b for _, _, b in parse_boxes(r["prompt"])]
            got = [b for _, _, b in parse_boxes(r["alt_prompt"] or "")]
            if variant == "neg_guidance":
                ok = len(got) == len(req) and all(
                    abs((g[2] - g[0]) - (q[2] - q[0])) < 2e-3 and abs((g[3] - g[1]) - (q[3] - q[1])) < 2e-3
                    for g, q in zip(got, req)) and all(_iou(g, q) <= 0.1 + 1e-6 for g in got for q in req)
            else:
                ok = len(got) == len(req) + 1
            n_ok += ok
        if n_ok < n_alt:
            problems.append(f"alt prompts OK in {n_ok} of {n_alt} (some can be 'best place' fallbacks)")
    else:
        problems.append("no alt_prompts.jsonl")
    diffs, changed = [], []
    for i in ids:
        a, b = img(folder, i), img(BASE, i)
        if a is None or b is None or a.shape != b.shape:
            continue
        d = np.abs(a - b).max(axis=2)
        diffs.append(d.mean())
        changed.append((d > 30).mean() * 100)
    rows.append((variant, lam, name, len(diffs), np.mean(diffs) if diffs else float("nan"),
                 np.mean(changed) if changed else float("nan"), n_ok, n_alt, problems))

print(f"baseline images: {BASE}")
print(f"{'variant':18s} {'λ':>5s} {'images':>6s} {'mean pixel diff':>15s} {'% pixels changed':>16s} "
      f"{'alt prompts ok':>14s}  problems")
for v, lam, name, n, md, ch, ok, na, pr in sorted(rows):
    print(f"{v:18s} {lam:5g} {n:6d} {md:15.1f} {ch:16.1f} {f'{ok}/{na}':>14s}  {'; '.join(pr) or '-'}")
print("Expected: the pixel change grows with λ inside each variant; every alt prompt OK; no problems.")
