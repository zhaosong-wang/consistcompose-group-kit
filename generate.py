"""
Group kit: COCO-Position generation with one suppression variant (Topic 1, Group 6).
DO NOT CHANGE THIS FILE. Start it only through submit.sh (it sets the right paths and names).

- Same model, settings (BASE_PARAMS["layout_t2i"]) and prompts as the original evaluation.
- Seed per image (42 + image id), so an image gets the same starting noise in every run, for every person,
  in any order: all runs are paired with each other and with Ita's runs.
- Resumable: images that already exist are skipped (start the same run again after a crash).
- Writes alt_prompts.jsonl (the C or D prompt of each image) and run_config.json in the run folder.
- --check_dir: setup check. Compares this setup (params, model snapshot, code) with Ita's, then generates the
  reference image with each reference variant (baseline, neg_guidance 1.6) and compares it with Ita's image.
  Verdict: PAIRED (identical images: runs pair with Ita's), UNPAIRED (same setup, other GPU numerics: you need
  your own baseline run), FAIL (different setup or code path).
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import random
import sys
import time
import zlib

import numpy as np
import torch
from PIL import Image

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
from suppression import VARIANTS, alt_prompt_for, generate  # noqa: E402

KIT_VERSION = "1.2"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def image_seed(base, image_id):
    """Stable seed for one image (same in every run and every order). Same function as Ita's script."""
    return (base * 1_000_003 + zlib.crc32(str(image_id).encode())) % (2 ** 31)


def fingerprint(repo, hf_home):
    """Setup facts that decide the images: model snapshot(s) and the ConsistCompose code files."""
    snaps = sorted(os.path.basename(p) for p in glob.glob(os.path.join(
        hf_home, "hub", "models--sensenova--ConsistCompose-BAGEL-7B-MoT", "snapshots", "*")))
    code = {}
    for f in sorted(glob.glob(os.path.join(repo, "consist_compose", "**", "*.py"), recursive=True)):
        rel = os.path.relpath(f, repo)
        if "__pycache__" in rel or rel == os.path.join("consist_compose", "suppression.py"):
            continue
        code[rel] = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
    return snaps, code


def run_check(args, data, inf, params, seed):
    ref = json.load(open(os.path.join(args.check_dir, "setup.json")))
    snaps, code = fingerprint(args.repo, os.environ.get("HF_HOME", ""))
    norm = lambda x: json.loads(json.dumps(x))
    same_params = norm(params) == norm(ref["params"])
    same_model = bool(set(snaps) & set(ref["model_snapshots"]))
    diff_code = sorted(k for k in set(code) | set(ref["code"]) if code.get(k) != ref["code"].get(k))
    print(f"SETUP params (BASE_PARAMS layout_t2i): {'SAME' if same_params else 'DIFFERENT'}"
          + ("" if same_params else f"  yours {norm(params)}  Ita's {ref['params']}"))
    print(f"SETUP model snapshot: {'SAME' if same_model else 'DIFFERENT'}  (yours {snaps}, Ita's {ref['model_snapshots']})")
    print(f"SETUP ConsistCompose code: {'SAME' if not diff_code else f'{len(diff_code)} files differ: {diff_code[:8]}'}")
    results = {}
    for path in sorted(glob.glob(os.path.join(args.check_dir, "*_bagel_*.jpg"))):
        tag, img_id = os.path.basename(path)[:-4].split("_bagel_")
        variant, lam = (tag.split("_lam") + ["0"])[:2]
        lam = float(lam)
        prompt = data[img_id]["ground_generate_prompt"]
        alt, _ = alt_prompt_for(variant, prompt, img_id, 0, 0.1)
        set_seed(image_seed(seed, img_id))
        out = os.path.join(args.run_dir, f"check_{tag}_{img_id}.jpg")
        generate(inf, prompt, variant, lam, alt, **params).save(out)
        a = np.asarray(Image.open(out).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
        d = np.abs(a - b)
        results[variant] = d.mean() < 1.0
        print(f"CHECK {tag} image {img_id}: {'IDENTICAL' if results[variant] else 'DIFFERENT'} "
              f"(max pixel difference {d.max()}, mean {d.mean():.2f})")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if not same_params or not same_model:
        verdict, why = "FAIL", "your model settings or model weights differ from Ita's"
    elif results and all(results.values()):
        verdict, why = "PAIRED", "your images are identical to Ita's: your runs pair with Ita's runs"
    elif results.get("baseline"):
        verdict, why = "FAIL", "baseline identical but a variant differs: the variant code path differs"
    elif diff_code:
        verdict, why = "FAIL", "images differ and your ConsistCompose code differs from Ita's (files above)"
    else:
        verdict, why = "UNPAIRED", (f"same setup, but your GPU ({gpu}) computes slightly different numbers, so the "
                                    "images differ from Ita's. Fine: your own baseline run (run 0) is added for you")
    print(f"CHECK RESULT: {verdict} ({why})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="sensenova/ConsistCompose-BAGEL-7B-MoT")
    ap.add_argument("--coco_path", required=True)
    ap.add_argument("--run_dir", required=True, help="images go to <run_dir>/images/")
    ap.add_argument("--variant", choices=VARIANTS, default="baseline")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--ids_file", required=True)
    ap.add_argument("--check_dir", default=None, help="reference/check_image folder: run the setup check")
    ap.add_argument("--repo", default=None, help="ConsistCompose folder (for the setup check)")
    args = ap.parse_args()
    seed, box_seed, max_iou = 42, 0, 0.1           # fixed for the whole group: do not change

    import consist_compose
    from consist_compose import ConsistComposeBagelModel
    from consist_compose.bagel import BASE_PARAMS
    print(f"ConsistCompose code used: {os.path.dirname(consist_compose.__file__)}", flush=True)
    if os.path.join("group_kit", "ref_code") not in consist_compose.__file__:
        print("WARNING: not the kit's bundled code (group_kit/ref_code). Results may not match Ita's.", flush=True)

    data = json.load(open(args.coco_path, encoding="utf-8"))
    ids = [l.strip() for l in open(args.ids_file) if l.strip()]
    missing = [i for i in ids if i not in data]
    if missing:
        raise SystemExit(f"ERROR: ids not in {args.coco_path}: {missing[:5]}")
    if args.variant in ("neg_guidance", "extra_suppression") and args.lam <= 0:
        raise SystemExit("ERROR: this variant needs lam > 0 (lam 0 = baseline)")
    if args.variant in ("baseline", "neg_cfg") and args.lam != 0:
        raise SystemExit("ERROR: baseline and neg_cfg have no lambda: use lam 0")

    params = dict(BASE_PARAMS["layout_t2i"])
    img_dir = os.path.join(args.run_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    info = {"kit_version": KIT_VERSION, "variant": args.variant, "lam": args.lam, "seed": seed, "box_seed": box_seed,
            "max_iou": max_iou, "ids_file": os.path.basename(args.ids_file), "n_images": len(ids), "params": params,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "python": platform.python_version(), "user": os.environ.get("USER"),
            "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    json.dump(info, open(os.path.join(args.run_dir, "run_config.json"), "w"), indent=2, default=str)

    model = ConsistComposeBagelModel(model_path=args.model_path, out_img_dir=img_dir, dtype="bf16")
    inf = model.inferencer

    if args.check_dir:
        run_check(args, data, inf, params, seed)
        return

    log = open(os.path.join(args.run_dir, "alt_prompts.jsonl"), "a")
    t0, done = time.time(), 0
    for n, img_id in enumerate(ids):
        out = os.path.join(img_dir, f"bagel_{img_id}.jpg")
        if os.path.exists(out):
            continue
        prompt = data[img_id]["ground_generate_prompt"]
        alt, alt_info = alt_prompt_for(args.variant, prompt, img_id, box_seed, max_iou)
        set_seed(image_seed(seed, img_id))
        image = generate(inf, prompt, args.variant, args.lam, alt, **params)
        image.save(out + ".part", format="JPEG")    # same JPEG settings as image.save(out)
        os.replace(out + ".part", out)             # no half-written .jpg after a crash
        log.write(json.dumps({"id": img_id, "variant": args.variant, "lam": args.lam, "prompt": prompt,
                              "alt_prompt": alt, "alt_boxes": alt_info}) + "\n")
        log.flush()
        done += 1
        print(f"[{n + 1}/{len(ids)}] {img_id} saved ({(time.time() - t0) / done:.0f} s per image)", flush=True)
    n_img = sum(os.path.exists(os.path.join(img_dir, f"bagel_{i}.jpg")) for i in ids)
    print(f"GENERATION DONE: {n_img} of {len(ids)} images in {img_dir}")


if __name__ == "__main__":
    main()
