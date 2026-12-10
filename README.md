# Group kit: λ sweep of the 3 suppression variants (Topic 1, Group 6)

**Goal:** find good λ (lambda, the push strength) values for 2 of our variants, on the same 100 images for everyone, and count the extra objects. Everyone uses the same code, seeds, images and counter, so all results can go into one table.

**Your job:** run the setup check once, run the run numbers that Ita gives you, then send Ita one results file. Most of the time is waiting for the GPU.

## Requirements (on your cluster: Lichtenberg, Ada, or any Linux GPU machine)
You need a working ConsistCompose + MIG-Bench setup (the same one you use for the normal evaluation):
- your ConsistCompose folder with `consist_compose/`, `eval/data/coco_position.jsonl` and `eval/MIG_Bench/`
  (with `coco_position_benchmark.py`, `GroundingDINO/` and `groundingdino_swint_ogc.pth`);
- a conda env that generates ConsistCompose images, and an env with GroundingDINO (may be the same env);
- the model `sensenova/ConsistCompose-BAGEL-7B-MoT` in a Hugging Face cache folder (and, if your GPU nodes have no
  internet, also the small models that MIG-Bench and GroundingDINO download the first time);
- one big GPU per job (an A100 works). Slurm is optional: without `sbatch` the jobs run in the background on this machine.
The setup check tells you if something is missing.

**The kit brings its own ConsistCompose code** (`group_kit/ref_code/`, Ita's version incl. her `bagel.py` changes). Jobs use that code, not the `consist_compose/` in your repo, so everyone generates with exactly the same code. Do not copy or edit `bagel.py` or other repo files; your repo is still needed for `eval/data`, `eval/MIG_Bench` and the model weights.

## What the variants do (short)
Each guided step mixes several predictions of the model (ConsistCompose, layout_t2i):

| Name | Prompt it uses |
|---|---|
| A | text + requested boxes |
| B | text, without boxes |
| C | text + **random wrong boxes** (each box moved away from its place) |
| D | text + requested boxes + **1 extra box** for one object |

| Variant | Formula (Y = what the step uses) | λ? |
|---|---|---|
| baseline | Y = B + 1.6·(X − B) (X = text guidance of A, scale 4) | no |
| neg_guidance | baseline − **λ·(C − B)**: push away from "objects at wrong places" | yes |
| neg_cfg | C replaces B | no |
| extra_suppression | baseline − **λ·(D − A)**: push away from "one object too many" | yes |

Ita already ran baseline, neg_cfg, neg_guidance λ 1.6 and extra_suppression λ 6.4 on these 100 images (in `reference/`). You run more λ values (see `runs.tsv`, or `bash group_kit/submit.sh list`).

## Steps (run everything from your ConsistCompose folder, on the login node)

**1. Put the kit in place.** Unzip so that you have `~/ConsistCompose/group_kit/` (with this README in it).

**2. Check your settings.** Open `group_kit/config.sh`. Only the lines marked `YOURS` may change: your ConsistCompose folder, your scratch folder, your 2 conda env names, where the model weights are cached, and **your cluster's job flags** (`SBATCH_FLAGS`: account, partition, GPU; `CUDA_MODULE` if your cluster needs one). On Lichtenberg (course kurs00110) the job flags are filled in by themselves. Then:
```bash
cd ~/ConsistCompose
bash group_kit/submit.sh preflight
```
It must print `PREFLIGHT: OK`. If it prints a PROBLEM, fix that line in `config.sh` and run it again.

**3. Setup check (about 15 minutes, 1 GPU job).**
```bash
bash group_kit/submit.sh check
```
When the job is finished (`bash group_kit/status.sh` no longer shows it waiting or running), look at the end of the log (the submit command prints the log path):
```bash
tail -5 <the log path that submit.sh printed>
```
The last line must start with `SETUP CHECK: PASS`. The check compares your setup with Ita's (model settings, model weights, code), makes 2 images (baseline and neg_guidance) and compares them with Ita's, and runs the counter and the scorer once. There are 2 good results:
- `PASS (PAIRED)`: your images are identical to Ita's. Your runs are compared with Ita's baseline.
- `PASS (UNPAIRED)`: same setup, but your GPU computes very slightly different numbers (normal on another cluster or GPU type), so your images differ from Ita's. Your runs are then compared with **your own baseline**: `submit.sh` adds that run (run 0) for you, about 2 GPU hours.

If it says FAIL, stop and send the log to Ita. The runs do not start before the check passes.

**4. Your runs (about 3 hours each on an A100, 1 GPU job each).** Ita tells you your run numbers. Example for runs 3 and 4:
```bash
bash group_kit/submit.sh run 3 4
```
Each job does everything: generates the 100 images → counts the extras → computes the MIG-Bench score (mIoU, AP).

**4b. Best-λ runs on 100, 300 or 800 images (optional, ask Ita which).** One command per image count; each starts the
baseline, neg_cfg, neg_guidance λ 1.6 and extra_suppression λ 1.6 on the same images (300 = the 100 + 200 fixed more):
```bash
bash group_kit/submit.sh best 100     # about 3 h per run
bash group_kit/submit.sh best 300     # about 8 h per run
bash group_kit/submit.sh best 800     # about 20 h per run
```

**5. Watch the progress (any time).**
```bash
bash group_kit/status.sh
```
`DONE` = finished. `stopped` = the job ended before the end (time limit, node problem): run the same `submit.sh run <number>` again. It continues where it stopped (finished images are kept).

**6. Send the results.** When all your runs show `DONE`:
```bash
bash group_kit/collect.sh
```
It makes one small file `results_<you>_<date>.tar.gz` (no images) and puts a copy in your ConsistCompose folder. In VS Code: right-click → Download, and send it to Ita. Then delete the copy (home space is small).

## Rules (so that all results fit together)
- Do **not** change any file except the `YOURS` lines in `config.sh`.
- Do **not** change λ values, seeds, the image list or the counter. A new λ idea → ask Ita, she adds it to `runs.tsv` for everyone.
- Never cancel jobs that are not yours. Big files go to scratch only (the kit does this).
- Do not push anything to the public `origin` repository.

## What you can look at
- Main metric: `extras/img` = high-confidence extra objects per image (inside + outside the requested boxes). **Lower is better.** `status.sh` shows it.
- Also: `precision` = wanted / (wanted + extras), `recall` = wanted / requested (must not drop).
- Compare your runs with the baseline (paired, on the same 100 images; `$S` = your folder from config.sh):
```bash
python group_kit/plot_lambda.py --ids group_kit/subset_100.txt --base group_kit/reference/baseline_sub100/extras \
    --out $S/group_kit_runs/lambda_extras.png $S/group_kit_runs/*_sub100/extras
```
  If you have your own baseline (UNPAIRED), the script uses it for your runs by itself.
- Counter pictures: `$S/group_kit_runs/<run>/extras/vis/` (red = requested box, green = wanted, orange = extra outside, purple = extra inside). To open one in VS Code: `code <path to the jpg>`.

## Files
| File | What it is |
|---|---|
| `submit.sh` | the one command (preflight, check, run, list) |
| `status.sh`, `collect.sh` | progress, pack results |
| `config.sh` | your paths (only the `YOURS` lines) |
| `runs.tsv` | the run list (number, variant, λ, name) |
| `job.sh` | what each GPU job does (started by submit.sh) |
| `generate.py`, `suppression.py` | generation and the variant formulas |
| `count_extras.py` | extra-object counter v7.3 (main metric: inside + outside) |
| `compare_extras.py` | one table for many runs |
| `plot_lambda.py` | graph + table: change in extras and recall vs λ, paired with the right baseline, 95% intervals |
| `test_kit.py`, `test_count_extras.py` | tests (the setup check runs them) |
| `subset_100.txt`, `subset_300.txt`, `all_800.txt` | the image lists (300 contains the 100) |
| `reference/`, `ref_code/` | Ita's reference images/results, and her ConsistCompose code that the jobs use |
| `AGENTS.md` | rules for coding agents (Claude Code, Codex, ...) |

## Problems
| You see | Do this |
|---|---|
| `PREFLIGHT: FAIL` | fix the named line in `config.sh` |
| `SETUP CHECK: FAIL (image differs)` | stop, send the log to Ita (different code, model or GPU) |
| `PASS (UNPAIRED)` | fine: your own baseline (run 0) is added to your runs for you |
| `PREFLIGHT` names a missing MIG-Bench / GroundingDINO file or the model | your ConsistCompose + MIG-Bench setup is not complete on this cluster: set it up as for the normal evaluation, or ask Ita |
| `CUDA out of memory` in a log | ask your cluster for a bigger GPU in `SBATCH_FLAGS` (e.g. `--gres=gpu:a100:1`), then run the same command again |
| no `sbatch` on your machine | fine: the kit runs the jobs in the background on this machine, one after another (`RUNNER=local`); keep the machine on |
| an error about `bagel.py` / `ConsistComposeBagelModel` / `dtype` | your kit is older than v1.2: get the new zip from Ita (it brings her `bagel.py`); do not edit your repo |
| status `stopped` | `bash group_kit/submit.sh run <number>` again |
| `RUN n: FAIL (scoring)` | run it again; if it fails 2 times, send the log to Ita |
| job waits long in the queue | normal (shared course GPUs); do not submit it again |
