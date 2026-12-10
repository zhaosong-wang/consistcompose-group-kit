# Rules for coding agents working with this kit

You help a student run a fixed experiment for the group. The results of several people must fit into one table. So your job is to **run** the kit, **not to improve it**.

## Hard rules
1. Do not edit any file in `group_kit/`, except the lines marked `YOURS` in `config.sh` (paths, env names, the cluster's job flags `SBATCH_FLAGS` / `CUDA_MODULE` / `RUNNER`, time limits). Not the code, not `runs.tsv`, not λ values, not seeds, not `subset_100.txt`, not `reference/`, not the counter.
2. Do not edit or copy files in the person's ConsistCompose repo (e.g. `bagel.py`). The kit brings its own ConsistCompose code in `group_kit/ref_code/` and the jobs use it. If an error mentions `bagel.py`, the kit is out of date: ask for the new kit.
3. Do not write new scripts that generate or score images. Use only `submit.sh`, `status.sh`, `collect.sh`, `compare_extras.py`.
4. Do not run the GPU work on a cluster login node. Only `submit.sh` starts GPU jobs (Slurm, or in the background on a machine without Slurm).
   `PASS (UNPAIRED)` is a good result: `submit.sh` then adds run 0 (the person's own baseline). Do not remove it.
5. Never cancel (`scancel`) a job that the student did not start with this kit. Ask before cancelling any job.
6. Write big files only to the scratch folder (the kit does this). The home folder is small.
7. Do not push to the public `origin` repository. Do not add yourself as an author or co-author anywhere.
8. If something fails, do not "fix" the kit. Report the exact error line and the log path to the student, who sends it to Ita.

## The only commands you need (from the ConsistCompose folder)
```bash
bash group_kit/submit.sh preflight     # must print PREFLIGHT: OK (else fix only YOURS lines in config.sh)
bash group_kit/submit.sh check         # setup check job; log last line must start with: SETUP CHECK: PASS (PAIRED or UNPAIRED)
bash group_kit/submit.sh run <n> [<n>] # the student's run numbers (from Ita)
bash group_kit/submit.sh best 100|300|800 # the best-λ set on 100/300/800 images (only if Ita asks)
bash group_kit/status.sh               # progress; "stopped" -> run the same submit.sh run <n> again
bash group_kit/collect.sh              # when all DONE: makes results_<user>_<date>.tar.gz for Ita
```

## How to report to the student
- After each step: the command, the last lines of its output, and the next step.
- Numbers: copy them from `status.sh` or `compare_extras.py`. Do not compute your own metrics and do not round differently.
- Main metric = `extras/img` (high-confidence extras inside + outside the boxes per image, lower is better). Also give `precision` and `recall`.
- With 100 images, differences of about 0.03 extras/img or less are likely noise. Say so; do not call them improvements.
- Results come from the kit only. If you are not sure, say what you are not sure about.
