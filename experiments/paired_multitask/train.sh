#!/usr/bin/env bash
set -euo pipefail

# Use the active OpenPI Python environment. RUN contains datasets, cache and pretrained/pi0_base.
run=$(cd "${1:?Pass the prepared run directory}" && pwd)
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$project/source/ambench_learn:$project/ext/openpi/src:$project/ext/openpi/packages/openpi-client/src"
export HF_LEROBOT_HOME="$run/datasets" HF_HOME="$run/cache/huggingface" OPENPI_DATA_HOME="$run/cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$run/cache/jax" WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
cd "$project"
pkg=ambench_learn.policies.pi
data=my-zzy/ambench_task12_paired_30hz_v1
pilot=my-zzy/ambench_task12_paired_pilot_30hz_v1
exp=task12_paired_full_60k_v1
smoke=task12_paired_full_smoke2_v1
common=(--work-dir "$run" --variant multitask --include-base-image)
training=(--finetune-mode full --batch-size 32 --fsdp-devices 1 --num-workers 8 --pretrained-checkpoint "$run/pretrained/pi0_base")
mkdir -p "$run/validation"
for split in pilot production; do
    id="$data"
    if [[ "$split" == pilot ]]; then id="$pilot"; fi
    python -m "$pkg.compute_norm_stats" "${common[@]}" --repo-id "$id" --artifact-dir "$run/validation/$split"
    python -m "$pkg.prompt_probe" --work-dir "$run" --repo-id "$id" --include-base-image --output "$run/validation/$split/prompts.json"
done
ckpts="$run/checkpoints/pi0_multitask_full_30hz_paired"
python -m "$pkg.train" "${common[@]}" "${training[@]}" --repo-id "$pilot" --steps 2 --exp-name "$smoke" --run-dir "$run/runs/$smoke"
python -m "$pkg.prompt_probe" --work-dir "$run" --repo-id "$pilot" --include-base-image --checkpoint "$ckpts/$smoke/1" --output "$run/validation/smoke-reload.json"
python -m "$pkg.train" "${common[@]}" "${training[@]}" --repo-id "$data" --steps 60000 --save-interval 1000 --keep-period 5000 --exp-name "$exp" --run-dir "$run/runs/$exp"
python -m "$pkg.prompt_probe" --work-dir "$run" --repo-id "$data" --include-base-image --checkpoint "$ckpts/$exp/59999" --output "$run/validation/final-reload.json"
