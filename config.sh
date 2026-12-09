# Group kit settings. This is the ONLY file you may change, and only the lines marked "YOURS".
# Every other value (lambda, seeds, image list, counter rules) is fixed for the whole group.
# Works on any Linux cluster with Slurm (Lichtenberg, Ada, ...) or on one GPU machine without Slurm.

# YOURS: your ConsistCompose folder (it must contain consist_compose/ and eval/MIG_Bench/)
REPO="${REPO:-$HOME/ConsistCompose}"

# YOURS: a folder with space (scratch / work). Runs, logs and results go to $S/group_kit_runs/.
#   Lichtenberg: $HPC_SCRATCH. Other clusters: your scratch or work folder (NOT a small home folder).
S="${S:-${HPC_SCRATCH:-}}"

# YOURS: the conda env that generates ConsistCompose images, and the env with GroundingDINO (MIG-Bench scoring).
# Both may be the same env.
GEN_ENV="${GEN_ENV:-cc}"
EVAL_ENV="${EVAL_ENV:-mig}"

# YOURS: where the model weights are cached (the folder that contains hub/models--sensenova--ConsistCompose-BAGEL-7B-MoT)
HF_HOME_DIR="${HF_HOME_DIR:-$S/hf}"
# YOURS: 1 = compute nodes have no internet (everything must be in HF_HOME_DIR already); 0 = they have internet
HF_OFFLINE="${HF_OFFLINE:-1}"

# YOURS (only if not found by itself): the conda "activate" script
if [ -z "${CONDA_ACTIVATE:-}" ]; then
  for c in "$HOME/miniforge3/bin/activate" "$HOME/miniconda3/bin/activate" "$HOME/anaconda3/bin/activate" \
           "$(conda info --base 2>/dev/null)/bin/activate"; do
    [ -f "$c" ] && CONDA_ACTIVATE="$c" && break
  done
fi

# YOURS: GPU jobs.
#   RUNNER: slurm (cluster with sbatch) or local (one GPU machine, no Slurm; jobs run in the background)
#   SBATCH_FLAGS: your cluster's account / partition / GPU flags. The model needs one big GPU (an A100 works;
#   with "CUDA out of memory", ask your cluster for a bigger GPU, e.g. --gres=gpu:a100:1).
#   CUDA_MODULE: a "module load" name if your cluster needs one, else leave it empty.
RUNNER="${RUNNER:-$(command -v sbatch >/dev/null && echo slurm || echo local)}"
SBATCH_FLAGS="${SBATCH_FLAGS:---gres=gpu:1 --cpus-per-task=8 --mem=64G}"
CUDA_MODULE="${CUDA_MODULE:-}"
RUN_TIME="${RUN_TIME:-06:00:00}"      # time limit of one run job (about 3 h on an A100; it continues if stopped)
CHECK_TIME="${CHECK_TIME:-01:00:00}"  # time limit of the setup check job

# Lichtenberg course kurs00110 (Ita's group): filled in by itself, no change needed there.
if [[ "$S" == */kurse/kurs00110/* ]]; then
  SBATCH_FLAGS="-A kurs00110 -p kurs00110 --reservation=kurs00110 -n 1 --gres=gpu:1 --cpus-per-task=8 --mem-per-cpu=8G"
  CUDA_MODULE="${CUDA_MODULE:-cuda/12.9.1-rccb}"
fi

# ---------------- fixed: do not change ----------------
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_ROOT="$S/group_kit_runs"
LOG_DIR="$OUT_ROOT/logs"
IDS_FILE="$KIT/subset_100.txt"
COCO_PATH="$REPO/eval/data/coco_position.jsonl"
