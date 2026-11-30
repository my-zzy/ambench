# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Single-task and multi-task π₀ recipes using the pinned OpenPI implementation."""

import dataclasses
from pathlib import Path

from openpi.models.pi0_config import Pi0Config
from openpi.training import config, optimizer, weight_loaders

REPO = Path(__file__).resolve().parents[5]
NAME = "pi0_pressbutton_lora_30hz"
DATASET = "my-zzy/pressbutton_30hz"
MULTITASK_DATASET = "my-zzy/ambench_contact3_30hz_v1"


def make_config(
    *,
    work_dir: Path,
    exp_name: str = "pressbutton_lora",
    batch_size: int = 1,
    steps: int = 10_000,
    resume: bool = False,
    repo_id: str | None = None,
    corrected: bool = False,
    pretrained_checkpoint: Path | None = None,
    finetune_mode: str = "lora",
    fsdp_devices: int = 1,
    num_workers: int = 2,
    multitask: bool = False,
    pushslider: bool = False,
    include_base_image: bool = False,
    peak_lr: float = 2.5e-5,
    end_lr: float = 2.5e-6,
    save_interval: int = 1000,
    keep_period: int = 5000,
) -> config.TrainConfig:
    """Build LoRA or full tuning with optional base RGB and unchanged wrist-only defaults."""
    if finetune_mode not in {"lora", "full"}:
        raise ValueError("finetune_mode must be 'lora' or 'full'")
    if min(batch_size, steps, fsdp_devices) < 1 or num_workers < 0:
        raise ValueError("Batch size, steps, and FSDP devices must be positive; workers must be nonnegative")
    if not 0 < end_lr <= peak_lr or min(save_interval, keep_period) < 1:
        raise ValueError("Require 0 < end_lr <= peak_lr and positive checkpoint intervals")
    if multitask and pushslider:
        raise ValueError("Select either the PushSlider or multi-task recipe")
    root = work_dir.expanduser().resolve()
    repo_id = repo_id or ("my-zzy/pushslider_30hz_terminal_v1" if pushslider else None)
    repo_id = repo_id or (
        MULTITASK_DATASET if multitask else "my-zzy/pressbutton_30hz_terminal_v2" if corrected else DATASET
    )
    checkpoint = pretrained_checkpoint or root / "pretrained/pi0_base"
    model = Pi0Config(
        paligemma_variant="gemma_2b_lora" if finetune_mode == "lora" else "gemma_2b",
        action_expert_variant="gemma_300m_lora" if finetune_mode == "lora" else "gemma_300m",
        action_horizon=30,
    )
    asset_name = "pi0_multitask_lora_30hz" if multitask else NAME + ("_corrected" if corrected else "")
    if pushslider:
        asset_name = "pi0_pushslider_lora_30hz_corrected"
    if include_base_image:
        asset_name += "_paired"
    base = config.get_config("pi0_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative")
    return dataclasses.replace(
        base,
        name=asset_name if finetune_mode == "lora" else asset_name.replace("_lora_", "_full_"),
        project_name="ambench_pi0_local",
        exp_name=exp_name,
        model=model,
        data=config.LeRobotAmBenchDataConfig(
            repo_id=repo_id,
            # Full tuning reuses the validated statistics without regenerating them.
            assets=(
                config.AssetsConfig(assets_dir=str(root / "assets" / asset_name))
                if finetune_mode == "full"
                else config.AssetsConfig()
            ),
            base_config=config.DataConfig(prompt_from_task=True),
            include_base_image=include_base_image,
            action_representation="ee_local_relative",
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(checkpoint / "params")),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        assets_base_dir=str(root / "assets"),
        checkpoint_base_dir=str(root / "checkpoints"),
        batch_size=batch_size,
        num_workers=num_workers,
        fsdp_devices=fsdp_devices,
        num_train_steps=steps,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=peak_lr,
            decay_steps=max(steps, 101) if finetune_mode == "full" else 10_000,
            decay_lr=end_lr,
        ),
        log_interval=1 if steps <= 10 else 20,
        save_interval=save_interval,
        keep_period=keep_period,
        resume=resume,
        overwrite=False,
        wandb_enabled=False,
        policy_metadata={
            "action_representation": "ee_local_relative",
            "policy_target_hz": 30,
            "action_horizon": 30,
            "camera_inputs": ["ee_camera", "base_camera"] if include_base_image else ["ee_camera"],
            **(
                {"multitask": True, "requires_prompt": True}
                if multitask
                else {"task_prompt": "push the slider to the right" if pushslider else "press the button"}
            ),
        },
    )
