# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a served OpenPI policy with controlled PushSlider contact loss."""

from __future__ import annotations

"""Launch Isaac Sim Simulator first."""

import argparse
import collections
import json
import socket
import time
import traceback
from pathlib import Path
from urllib.parse import urlparse

from isaaclab.app import AppLauncher

from ambench_learn.eval.common import (
    EvalBatch,
    add_common_eval_args,
    build_common_eval_metadata,
    configure_env_cfg,
    make_scene_camera_cfg,
    resolve_eval_output_dir,
    run_evaluation_batches,
    validate_common_eval_args,
    validate_video_camera_names,
    wrap_video,
)
from ambench_learn.eval.run import EvalRun

# add argparse arguments
parser = argparse.ArgumentParser(description="Evaluate OpenPI policies zero-shot on Isaac Lab environments.")
add_common_eval_args(parser)
parser.add_argument("--contact-loss-cases", type=Path, required=True)
parser.add_argument("--case-offset", type=int, default=0)
parser.add_argument("--rollout-seed-base", type=int, default=None)
parser.add_argument("--scene-video-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=None)
parser.add_argument("--record-inference-timing", action="store_true")
parser.add_argument(
    "--record-runtime-timing", action="store_true", help="Record batch wall time and simulator step time."
)
parser.add_argument("--prompt", type=str, default=None, help="Language instruction prompt (required).")
parser.add_argument("--host", type=str, default="localhost", help="Host running the remote OpenPI policy server.")
parser.add_argument("--port", type=int, default=8000, help="Port used by the remote OpenPI policy server.")
parser.add_argument(
    "--n-action-steps",
    type=int,
    default=8,
    help="Number of low-rate policy actions to execute before replanning.",
)
parser.add_argument(
    "--policy-target-hz",
    type=int,
    default=None,
    help="Policy action rate. If set below env rate, each low-rate action is expanded to env-rate actions.",
)
parser.add_argument(
    "--policy-id",
    type=str,
    default=None,
    help="Optional human-readable identifier for the policy served at --host/--port.",
)
parser.add_argument(
    "--connect-timeout-s",
    type=float,
    default=10.0,
    help="Maximum time to wait for the policy server TCP connection before starting Isaac Sim.",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
all_contact_cases = json.loads(args_cli.contact_loss_cases.read_text())
contact_cases = all_contact_cases[args_cli.case_offset : args_cli.case_offset + args_cli.num_rollouts]
if len(contact_cases) != args_cli.num_rollouts:
    parser.error("Insufficient contact-loss cases")
if args_cli.output_dir is None or Path(args_cli.output_dir).exists():
    parser.error("A new --output-dir is required")
if args_cli.task != "PushSlider-Am-FAHexa-Abs-PID-Direct-v0" or args_cli.disturbance:
    parser.error("This protocol requires ordinary PushSlider FAHexa PID physics")
try:
    validate_common_eval_args(args_cli)
except ValueError as error:
    parser.error(str(error))
if not args_cli.prompt:
    parser.error("--prompt is required.")
if args_cli.n_action_steps < 1:
    parser.error(f"--n-action-steps must be >= 1, got {args_cli.n_action_steps}")
if args_cli.policy_target_hz is not None and args_cli.policy_target_hz < 1:
    parser.error(f"--policy-target-hz must be >= 1, got {args_cli.policy_target_hz}")
if args_cli.connect_timeout_s <= 0:
    parser.error(f"--connect-timeout-s must be > 0, got {args_cli.connect_timeout_s}")

# Fail before launching Isaac Sim when the configured policy server cannot be reached.
parsed_host = urlparse(args_cli.host if "://" in args_cli.host else f"//{args_cli.host}")
socket_host = parsed_host.hostname or args_cli.host
socket_port = parsed_host.port or args_cli.port
try:
    with socket.create_connection((socket_host, socket_port), timeout=args_cli.connect_timeout_s):
        pass
except OSError as error:
    parser.error(f"Could not connect to OpenPI server at {socket_host}:{socket_port}: {error}")

# Launch the simulator.
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

from typing import Any

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import numpy as np
import torch
from isaaclab.utils.seed import configure_seed
from isaaclab_tasks.utils import parse_env_cfg
from openpi_client import websocket_client_policy

import ambench.tasks  # noqa: F401
from ambench.evaluation import SuccessCriteriaTracker
from ambench.recording import RecordVideo
from ambench_learn.data.action_resampling import compute_stride
from ambench_learn.eval.contact_loss import ContactLossTrial, MeasuredPushSlider
from ambench_learn.data.action_semantics import (
    resolve_eval_action_semantics as _resolve_eval_action_semantics,
)
from ambench_learn.policies.pi.eval_utils import (
    build_openpi_example,
    default_action_for_env,
    expand_policy_actions,
)

# set numpy print options
np.set_printoptions(precision=4, suppress=True, floatmode="fixed")


def _run_rollout_batch(
    args: argparse.Namespace,
    client: Any,
    env: Any,
    eval_run: EvalRun,
    batch: EvalBatch,
    action_semantics: str,
    max_timesteps: int,
) -> bool:
    num_envs = env.unwrapped.num_envs
    env_indices = list(range(num_envs))
    tracked_env_indices = list(range(batch.size))
    reset_start = time.perf_counter()
    if batch.seed is None:
        raw_obs, _ = env.reset()
    else:
        raw_obs, _ = env.reset(seed=batch.seed)
    reset_seconds = time.perf_counter() - reset_start
    contact_trials = [
        ContactLossTrial(env, i, contact_cases[batch.start + i], eval_run.output_dir, batch.start + i)
        for i in tracked_env_indices
    ]
    env.unwrapped.record_contact_measurements = True
    loop_start = time.perf_counter()
    simulator_seconds = 0.0
    inference_seconds = 0.0
    inference_calls = 0
    vector_steps = 0

    action_plans: list[collections.deque[torch.Tensor]] = [collections.deque() for _ in env_indices]
    success = [False for _ in env_indices]
    done = [env_index not in tracked_env_indices for env_index in env_indices]
    executed_steps = [0 for _ in env_indices]
    termination_reasons = ["not_evaluated" if done[env_index] else "timeout" for env_index in env_indices]
    success_criteria = [SuccessCriteriaTracker(env_index=env_index) for env_index in env_indices]
    latest_tracking: list[dict[str, Any] | None] = [None for _ in env_indices]
    for env_index in tracked_env_indices:
        eval_run.start_rollout(rollout_idx=batch.start + env_index, batch_env_index=env_index)

    stop_evaluation = False
    for step in range(max_timesteps):
        if not simulation_app.is_running() or simulation_app.is_exiting():
            stop_evaluation = True
            for env_index in tracked_env_indices:
                if not done[env_index]:
                    termination_reasons[env_index] = "app_stopped"
            break
        if all(done):
            break

        # Refill per-environment plans as needed and assemble the next action batch.
        action_rows = []
        for env_index in env_indices:
            if done[env_index]:
                action_row = default_action_for_env(
                    env,
                    action_semantics=action_semantics,
                    env_index=env_index,
                )
            else:
                trial = contact_trials[env_index]
                forced = trial.override(raw_obs, step)
                if trial.force_fresh_plan:
                    action_plans[env_index].clear()
                    trial.force_fresh_plan = False
                if forced is not None:
                    trial.last_command = forced.clone()
                    action_rows.append(forced.reshape(env.action_space.shape[-1]))
                    continue
                if not action_plans[env_index]:
                    example = build_openpi_example(
                        raw_obs,
                        env,
                        env_index=env_index,
                        action_semantics=action_semantics,
                        prompt=args.prompt,
                    )
                    inference_start = time.perf_counter()
                    output = client.infer(example)
                    roundtrip_seconds = time.perf_counter() - inference_start
                    inference_seconds += roundtrip_seconds
                    inference_calls += 1
                    if args.record_inference_timing:
                        with (eval_run.output_dir / "policy_inference.jsonl").open("a") as timing_file:
                            timing_file.write(
                                json.dumps(
                                    {
                                        "rollout_index": batch.start + env_index,
                                        "env_index": env_index,
                                        "step": step,
                                        "roundtrip_ms": roundtrip_seconds * 1000,
                                        "server_infer_ms": output.get("server_timing", {}).get("infer_ms"),
                                    }
                                )
                                + "\n"
                            )
                    actions = np.asarray(output["actions"], dtype=np.float32).copy()
                    action_plans[env_index] = expand_policy_actions(
                        actions,
                        env,
                        action_semantics=action_semantics,
                        n_action_steps=int(args.n_action_steps),
                        action_execution_stride=int(args.action_execution_stride),
                        env_index=env_index,
                    )
                action_row = action_plans[env_index].popleft()
                trial.last_command = action_row.clone()
            action_rows.append(action_row.reshape(env.action_space.shape[-1]))
        actions_env = torch.stack(action_rows, dim=0).to(device=env.unwrapped.device, dtype=torch.float32)

        simulator_start = time.perf_counter()
        raw_obs, reward, terminated, truncated, info = env.step(actions_env)
        simulator_seconds += time.perf_counter() - simulator_start
        vector_steps += 1
        actions_are_nan = torch.isnan(actions_env).flatten(start_dim=1).any(dim=1)
        stepped_env_indices = [env_index for env_index in tracked_env_indices if not done[env_index]]

        # Update per-environment tracking and completion state.
        for env_index in tracked_env_indices:
            if done[env_index]:
                continue

            executed_steps[env_index] += 1
            contact_trials[env_index].record(step, actions_env[env_index])
            success_criteria[env_index].update(info)
            episode_done = (
                bool(terminated[env_index].item())
                or bool(truncated[env_index].item())
                or bool(actions_are_nan[env_index].item())
            )
            if eval_run.tracking_enabled and not episode_done:
                latest_tracking[env_index] = eval_run.record_timestep(
                    env=env,
                    raw_obs=raw_obs,
                    rollout_idx=batch.start + env_index,
                    timestep=executed_steps[env_index],
                    env_index=env_index,
                    batch_env_index=env_index,
                )

            if contact_trials[env_index].phase == "invalid_injection":
                done[env_index] = True
                termination_reasons[env_index] = "injection_not_verified"
            elif bool(terminated[env_index].item()):
                success[env_index] = True
                done[env_index] = True
                termination_reasons[env_index] = "success"
            elif bool(actions_are_nan[env_index].item()):
                done[env_index] = True
                termination_reasons[env_index] = "nan_action"
            elif bool(truncated[env_index].item()):
                done[env_index] = True
                termination_reasons[env_index] = "timeout"

        representative_env = next(
            (env_index for env_index in tracked_env_indices if latest_tracking[env_index] is not None),
            tracked_env_indices[0],
        )
        mean_reward = sum(float(reward[env_index].item()) for env_index in stepped_env_indices) / len(
            stepped_env_indices
        )
        eval_run.print_progress(
            rollout_batch=batch.label(),
            step=step + 1,
            active=(sum(not done[index] for index in tracked_env_indices), batch.size),
            reward=mean_reward,
            tracking_record=latest_tracking[representative_env],
            tracking_env_index=representative_env,
            progress_every=args.progress_every,
        )

    if args.record_runtime_timing:
        timing = {
            "batch_start": batch.start,
            "batch_size": batch.size,
            "reset_seconds": reset_seconds,
            "loop_seconds": time.perf_counter() - loop_start,
            "simulator_step_seconds": simulator_seconds,
            "inference_roundtrip_seconds": inference_seconds,
            "inference_calls": inference_calls,
            "vector_steps": vector_steps,
            "simulated_seconds": vector_steps * float(env.unwrapped.dt),
            "simulator_timing_scope": "env.step, including control, physics, rendering, and video recording",
        }
        with (eval_run.output_dir / "runtime_timing.jsonl").open("a") as timing_file:
            timing_file.write(json.dumps(timing) + "\n")

    # Finalize every rollout represented by this vectorized batch.
    for env_index in tracked_env_indices:
        rollout_idx = batch.start + env_index
        contact_result = contact_trials[env_index].finish(
            success[env_index], executed_steps[env_index], termination_reasons[env_index]
        )
        rollout_record = eval_run.finish_rollout(
            rollout_idx,
            batch_env_index=env_index,
            success=success[env_index],
            executed_steps=executed_steps[env_index],
            subtask_completion=success_criteria[env_index].completion_fraction,
            termination_reason=termination_reasons[env_index],
            extra={**success_criteria[env_index].to_record(), "contact_loss": contact_result},
        )
        eval_run.print_rollout_finished(rollout_record, total=args.num_rollouts)
    return stop_evaluation


def main() -> None:
    args = args_cli
    configure_seed(args.seed)
    client = websocket_client_policy.WebsocketClientPolicy(host=socket_host, port=socket_port)
    server_metadata = client.get_server_metadata()
    run_dir = resolve_eval_output_dir(policy="PI", task=args.task, output_dir=args.output_dir)

    scene_camera_cfg = (
        make_scene_camera_cfg() if args.save_video and "scene_camera" in args.video_camera_names else None
    )
    if scene_camera_cfg is not None and args.scene_video_size is not None:
        scene_camera_cfg.width, scene_camera_cfg.height = args.scene_video_size
    env_cfg = configure_env_cfg(
        parse_env_cfg=parse_env_cfg,
        task=args.task,
        device=args.device,
        num_envs=args.num_envs,
        seed=args.seed,
        episode_length_s=args.episode_length_s,
        disturbance=args.disturbance,
        scene_camera_cfg=scene_camera_cfg,
    )
    # Match the verified rendering cadence. The fixed scene matches recovery collection.
    assert abs(env_cfg.sim.dt - 1 / 120) < 1e-10 and env_cfg.decimation == 1
    assert env_cfg.episode_length_s == 26 and not env_cfg.enable_saturation
    env_cfg.sim.render_interval = 1
    env_cfg.robot_profile.ee_camera.update_period = 1 / 120
    env_cfg.num_rerenders_on_reset = 1
    env_cfg.slider_cfg.spawn.activate_contact_sensors = True
    env_cfg.events.randomize_wall_pose.params["pose_range"] = {"x": (0, 0), "y": (0, 0), "pitch": (0, 0)}
    env_cfg.events.randomize_slider_position.params.update(y_range=(0, 0), z_range=(0, 0))
    env = MeasuredPushSlider(cfg=env_cfg)
    env.slider_body_index = env.slider.find_bodies("Slider")[0][0]
    import carb.settings

    settings = carb.settings.get_settings()
    rendering = {
        key: settings.get(key)
        for key in ("/rtx/post/aa/op", "/rtx-transient/dldenoiser/enabled", "/isaaclab/rendering/rendering_mode")
    }
    assert rendering["/rtx-transient/dldenoiser/enabled"] is True
    assert rendering["/isaaclab/rendering/rendering_mode"] == "balanced"
    assert rendering["/rtx/post/aa/op"] == 3
    print("VERIFIED_EVAL_RENDERING", json.dumps(rendering), flush=True)
    env_fps = round(1.0 / float(env.unwrapped.dt))
    args.action_execution_stride = 1
    if args.policy_target_hz is not None:
        args.action_execution_stride = compute_stride(env_fps, int(args.policy_target_hz))
    action_semantics = _resolve_eval_action_semantics(env)
    video_camera_names = validate_video_camera_names(env, args.video_camera_names) if args.save_video else []

    # Record the resolved policy and execution settings with the evaluation.
    eval_overrides = {
        key: value
        for key, value in {
            "n_action_steps": args.n_action_steps,
            "policy_target_hz": args.policy_target_hz,
            "action_execution_stride": args.action_execution_stride,
        }.items()
        if value is not None
    }
    eval_run = EvalRun(
        output_dir=run_dir,
        policy="PI",
        task=args.task,
        policy_source=f"ws://{socket_host}:{socket_port}",
        requested_rollouts=args.num_rollouts,
        num_envs=args.num_envs,
        action_semantics=action_semantics,
        metadata={
            **build_common_eval_metadata(args, output_dir=run_dir),
            "Policy ID": args.policy_id,
            "Contact loss protocol": {
                "cases": contact_cases,
                "scene": "fixed recovery-collection scene",
                "policy_before_and_after_loss": True,
                "scripted_recovery": False,
                "loss_rule": "Six consecutive 30 Hz samples: force <0.1N, width <15mm, normal separation >280mm",
                "regrasp_rule": "At least five aligned/enclosed 30Hz samples, >=15mm slider motion, contact >0.1N",
                "recovery_success": "Verified loss, verified regrasp, >=20mm additional movement and native completion",
                "saturation_enabled": False,
                "episode_seconds": 26,
            },
            "Rollout seed base": args.seed if args.rollout_seed_base is None else args.rollout_seed_base,
            "Scene video resolution": args.scene_video_size,
            "Prompt": args.prompt,
            "Server metadata": server_metadata,
            "Eval overrides": eval_overrides or None,
        },
    )
    eval_run.print_startup()
    env, video_folder = wrap_video(
        env,
        enabled=args.save_video,
        output_dir=run_dir,
        camera_names=video_camera_names,
        name_prefix="pi-eval",
        record_video_cls=RecordVideo,
    )
    max_timesteps = env.unwrapped.max_episode_length

    def run_batch(batch: EvalBatch) -> bool:
        return _run_rollout_batch(args, client, env, eval_run, batch, action_semantics, max_timesteps)

    run_evaluation_batches(
        eval_run=eval_run,
        env=env,
        simulation_app=simulation_app,
        requested_rollouts=args.num_rollouts,
        num_envs=env.unwrapped.num_envs,
        run_batch=run_batch,
        base_seed=args.seed if args.rollout_seed_base is None else args.rollout_seed_base,
        video_folder=video_folder,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Kit's fast shutdown can exit before Python prints the pending exception.
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
