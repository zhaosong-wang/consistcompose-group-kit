"""
Group kit tests. No GPU, about 10 seconds. Run by the setup check; also by hand:
    python group_kit/test_kit.py --coco ~/ConsistCompose/eval/data/coco_position.jsonl
Prints "ALL KIT TESTS PASSED" at the end. Does not need pytest (it uses it for the counter tests if it is there).
"""
import argparse
import csv
import json
import os
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
FAILED = []


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def test_formula():
    """Hand-computed: A=(1,0), T0=(0,0), B=(0.5,0), C or D=(0,2), text scale 4, w 1.6, lambda 1.
    X = (4,0); Y = B + 1.6 (X - B) = (6.1, 0).
    neg_guidance: Y - (C - B) = (6.6, -2), renorm to |A| = 1 -> (0.95702, -0.29001).
    extra_suppression: Y - (D - A) = (7.1, -2) -> (0.96254, -0.27114). baseline, neg_cfg: (1, 0)."""
    import torch
    from suppression import combine
    A, T0, B, E = (torch.tensor(v) for v in ([1., 0.], [0., 0.], [0.5, 0.], [0., 2.]))
    want = {"baseline": (1.0, 0.0), "neg_cfg": (1.0, 0.0),
            "neg_guidance": (0.95702, -0.29001), "extra_suppression": (0.96254, -0.27114)}
    for v, (a, b) in want.items():
        y = combine(A, T0, B, E, 4.0, 1.6, v, 1.0).tolist()
        check(f"formula {v}", abs(y[0] - a) < 1e-4 and abs(y[1] - b) < 1e-4, f"got {y}")


def test_seed():
    """Seed per image = the same function as Ita's runs (values from Ita's script)."""
    from generate import image_seed
    check("seed per image", image_seed(42, "202") == 1371565725 and image_seed(42, "1") == 106811061)


def test_subset(coco):
    ids = [l.strip() for l in open(os.path.join(KIT, "subset_100.txt")) if l.strip()]
    check("subset has 100 different ids", len(ids) == 100 and len(set(ids)) == 100, f"{len(ids)} ids")
    p300 = os.path.join(KIT, "subset_300.txt")
    if os.path.exists(p300):
        i300 = [l.strip() for l in open(p300) if l.strip()]
        check("subset_300: 300 different ids, contains all 100", len(set(i300)) == 300 == len(i300) and set(ids) <= set(i300))
    else:
        check("subset_300.txt present", False, "run prepare_kit.sh")
    if coco:
        data = json.load(open(coco, encoding="utf-8"))
        check("all subset ids are in coco_position.jsonl", all(i in data for i in ids))
        if os.path.exists(p300):
            check("all subset_300 ids are in coco_position.jsonl", all(i in data for i in i300))


def test_runs_tsv():
    from suppression import VARIANTS
    rows = list(csv.DictReader(open(os.path.join(KIT, "runs.tsv")), delimiter="\t"))
    ok = len(rows) > 0 and len({r["run"] for r in rows}) == len(rows)
    for r in rows:
        lam = float(r["lam"])
        sets = ("sub100", "sub300", "all800")
        if r["variant"] in ("baseline", "neg_cfg"):    # no λ
            ok &= lam == 0 and r["name"] in [f"{r['variant']}_{x}" for x in sets]
            continue
        ok &= r["variant"] in VARIANTS and r["variant"] in ("neg_guidance", "extra_suppression") and lam > 0
        ok &= r["name"] in [f"{r['variant']}_lam{r['lam']}_{x}" for x in sets]
    ok &= len({r["name"] for r in rows}) == len(rows)
    check("runs.tsv: unique names, valid variants, λ > 0 only for the push variants, sets sub100/sub300/all800", ok)


def test_alt_prompts(coco):
    """The random C / D boxes must be exactly the same as in Ita's runs (paired runs)."""
    from suppression import alt_prompt_for
    folder = os.path.join(KIT, "reference", "alt_prompts")
    if not os.path.isdir(folder):
        check("reference alt prompts present", False, "reference/alt_prompts missing: run prepare_kit.sh")
        return
    for fn in sorted(os.listdir(folder)):
        variant = fn.replace(".jsonl", "")
        rows = [json.loads(l) for l in open(os.path.join(folder, fn)) if l.strip()]
        same = sum(alt_prompt_for(variant, r["prompt"], r["id"])[0] == r["alt_prompt"] for r in rows)
        check(f"C/D prompts = Ita's ({variant}, {len(rows)} images)", same == len(rows) and len(rows) > 0,
              f"{same} of {len(rows)} the same")


def test_reference_check_files():
    d = os.path.join(KIT, "reference", "check_image")
    have = os.listdir(d) if os.path.isdir(d) else []
    ok = "setup.json" in have and any(f.startswith("baseline_bagel_") for f in have) \
        and any(f.startswith("neg_guidance_lam") for f in have)
    check("reference check files (setup.json, baseline and neg_guidance images)", ok, "run prepare_kit.sh")
    check("bundled ConsistCompose code (ref_code/consist_compose)",
          os.path.isfile(os.path.join(KIT, "ref_code", "consist_compose", "__init__.py")), "run prepare_kit.sh")


def test_counter():
    try:
        import pytest
    except ImportError:
        print("skip  counter tests (pytest not installed in this env)")
        return
    code = pytest.main(["-q", os.path.join(KIT, "test_count_extras.py"), "-p", "no:cacheprovider"])
    check("counter tests (test_count_extras.py)", code == 0)


def compare_check(per_image):
    """Setup check: the counter result on Ita's reference image must equal Ita's result for that image."""
    ref = {r["id"]: r for r in csv.DictReader(open(os.path.join(KIT, "reference", "baseline_sub100", "extras", "per_image.csv")))}
    keys = ["requested", "wanted", "extra_inside", "extra_outside", "extra_lowconf", "extra_small", "check", "missing"]
    for r in csv.DictReader(open(per_image)):
        mine, ita = {k: r[k] for k in keys}, {k: ref[r["id"]][k] for k in keys}
        check(f"counter on image {r['id']} = Ita's counter", mine == ita, f"yours {mine}, Ita's {ita}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=None, help="eval/data/coco_position.jsonl (to check the subset ids)")
    ap.add_argument("--compare_check", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.compare_check:
        compare_check(a.compare_check)
    else:
        test_formula(); test_seed(); test_subset(a.coco); test_runs_tsv(); test_alt_prompts(a.coco)
        test_reference_check_files(); test_counter()
    if FAILED:
        print(f"KIT TESTS FAILED: {FAILED}")
        sys.exit(1)
    print("ALL KIT TESTS PASSED")


if __name__ == "__main__":
    main()
