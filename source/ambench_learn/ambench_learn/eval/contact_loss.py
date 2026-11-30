# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Controlled contact-loss injection and independent learned-recovery scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.sensors import ContactSensor, ContactSensorCfg

from ambench.policies.scripted.push_slider_recovery import interpolate_command
from ambench.policies.utils import compute_wall_axes
from ambench.tasks.push_slider.push_slider_env import PushSlider
from ambench_learn.policies.pi.eval_utils import default_action_for_env

PHASES = ("policy_before", "departure", "loss_hold", "policy_after", "invalid_injection")


class MeasuredPushSlider(PushSlider):
    """Capture physical measurements before automatic episode reset."""

    def _setup_scene(self) -> None:
        super()._setup_scene()
        root = self.cfg.slider_cfg.prim_path.replace("env_.*", "env_0")
        prims = sim_utils.get_all_matching_child_prims(root, lambda prim: prim.GetName() == "Slider")
        if len(prims) != 1:
            raise RuntimeError("Expected one slider contact body")
        path = str(prims[0].GetPath()).replace("/env_0/", "/env_.*/")
        self.slider_contact = ContactSensor(ContactSensorCfg(prim_path=path, update_period=0.0))
        self.scene.sensors["slider_contact_eval"] = self.slider_contact

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated, truncated = super()._get_dones()
        if getattr(self, "record_contact_measurements", False):
            origins = self.scene.env_origins
            values = {
                "slider_joint_pos": self.slider.data.joint_pos[:, self.slider_joint_idx],
                "slider_joint_vel": self.slider.data.joint_vel[:, self.slider_joint_idx],
                "slider_body_pos": self.slider.data.body_link_pos_w[:, self.slider_body_index] - origins,
                "contact_force_w": self.slider_contact.data.net_forces_w[:, 0],
                "ee_pos": self.robot.data.body_link_pos_w[:, self.ee_link_idx] - origins,
                "ee_quat": self.robot.data.body_link_quat_w[:, self.ee_link_idx],
                "gripper_width": self.robot.data.joint_pos[:, self.gripper_joint_ids].sum(dim=1),
                "robot_root_state": self.robot.data.root_state_w,
                "robot_joint_pos": self.robot.data.joint_pos,
                "robot_joint_vel": self.robot.data.joint_vel,
            }
            self.contact_measurements = {k: v.detach().cpu().numpy().copy() for k, v in values.items()}
        return terminated, truncated


class ContactLossTrial:
    """Override only the forced departure; the learned policy owns all other actions."""

    def __init__(self, env: Any, index: int, case: dict, output_dir: Path, rollout: int) -> None:
        self.env, self.index, self.case = env.unwrapped, index, case
        self.output_dir, self.rollout = output_dir, rollout
        normal, wall_y, _ = compute_wall_axes(self.env.wall.data.root_quat_w[index])
        self.normal, self.direction = normal, -wall_y
        self.normal_np = normal.detach().cpu().numpy()
        self.direction_np = self.direction.detach().cpu().numpy()
        self.last_command = default_action_for_env(env, action_semantics="ee_absolute", env_index=index)
        start = float(self.env.slider.data.joint_pos[index, self.env.slider_joint_idx])
        self.trigger_position = start + case["progress"] * (self.env.cfg.slider_pushed_threshold - start)
        self.start_position = start
        self.phase = "policy_before"
        self.phase_start = 0
        self.loss_count = 0
        self.recovery_start_step = None
        self.regrasp_step = None
        self.regrasp_position = None
        self.enclosure_start_position = None
        self.enclosure_count = 0
        self.events: list[dict] = []
        self.trace: list[dict] = []
        self.force_fresh_plan = False
        self.release_observation: dict | None = None

    def transition(self, phase: str, step: int) -> None:
        self.phase, self.phase_start = phase, step
        event = {"phase": phase, "step": step, "time_s": step * self.env.dt}
        self.events.append(event)
        print("CONTACT_LOSS_EVENT", json.dumps({"rollout": self.rollout, "case": self.case["id"], **event}), flush=True)

    def override(self, obs: dict, step: int) -> torch.Tensor | None:
        """Return forced commands, or None to request the learned policy's action."""
        state = obs["policy"][self.index]
        force = float(torch.linalg.vector_norm(self.env.slider_contact.data.net_forces_w[self.index, 0]))
        position = float(state["slider_pos"].item())
        if self.phase == "policy_before" and step % 4 == 0 and position >= self.trigger_position and force > 0.1:
            self.depart_start = self.last_command.clone()
            self.depart_target = self.depart_start.clone()
            self.depart_target[:3] -= self.normal * self.case["outward_m"]
            self.depart_target[:3] += self.direction * self.case["tangent_m"]
            self.depart_target[2] += self.case["height_m"]
            self.force_fresh_plan = True
            self.trigger_actual_position = position
            self.transition("departure", step)
        if self.phase == "departure":
            elapsed = (step - self.phase_start + 1) * self.env.dt
            command = interpolate_command(
                self.depart_start, self.depart_target, elapsed / self.case["departure_seconds"]
            )
            if elapsed >= self.case["departure_seconds"]:
                self.transition("loss_hold", step + 1)
            return command
        if self.phase == "loss_hold":
            if step % 4 == 0:
                slider = self.env.slider.data.body_link_pos_w[self.index, self.env.slider_body_index]
                slider = slider - self.env.scene.env_origins[self.index]
                separation = float(torch.dot(slider - state["ee_pos"], self.normal))
                lost = force < 0.1 and float(state["gripper_width"].item()) < 0.015 and separation > 0.28
                self.loss_count = self.loss_count + 1 if lost else 0
                if self.loss_count >= 6:
                    self.recovery_start_step = step
                    self.force_fresh_plan = True
                    self.release_observation = {k: v.detach().cpu().tolist() for k, v in state.items()}
                    self.transition("policy_after", step)
                    return None
                if (step - self.phase_start) * self.env.dt >= 2.0:
                    self.transition("invalid_injection", step)
            return self.depart_target.clone()
        if self.phase == "invalid_injection":
            return self.last_command
        return None

    def record(self, step: int, action: torch.Tensor) -> None:
        """Score observed regrasp without commanding a teacher probe or approach."""
        row = {k: v[self.index].copy() for k, v in self.env.contact_measurements.items()}
        row.update(action=action.detach().cpu().numpy().copy(), phase=np.asarray(PHASES.index(self.phase)))
        self.trace.append(row)
        if self.phase != "policy_after" or (step + 1) % 4:
            return
        delta = row["slider_body_pos"] - row["ee_pos"]
        separation = float(np.dot(delta, self.normal_np))
        aligned = abs(float(delta[2])) < 0.025 and abs(float(np.dot(delta, self.direction_np))) < 0.04
        enclosed = row["gripper_width"] > 0.025 and 0.20 < separation < 0.26 and aligned
        position = float(row["slider_joint_pos"])
        if not enclosed:
            self.enclosure_count = 0
            self.enclosure_start_position = None
            return
        if self.enclosure_count == 0:
            self.enclosure_start_position = position
        self.enclosure_count += 1
        moved = position - self.enclosure_start_position >= 0.015
        if (
            self.regrasp_step is None
            and self.enclosure_count >= 5
            and moved
            and np.linalg.norm(row["contact_force_w"]) > 0.1
        ):
            self.regrasp_step, self.regrasp_position = step + 1, position
            self.events.append({"phase": "regrasp_verified", "step": step + 1, "time_s": (step + 1) * self.env.dt})
            print("REGRASP_VERIFIED", self.rollout, step + 1, flush=True)

    def finish(self, native_success: bool, steps: int, termination: str) -> dict:
        final_position = float(self.trace[-1]["slider_joint_pos"]) if self.trace else self.start_position
        resumed = None if self.regrasp_position is None else final_position - self.regrasp_position
        verified = bool(
            native_success and self.recovery_start_step is not None and resumed is not None and resumed >= 0.02
        )
        if verified:
            outcome = "recovered"
        elif self.recovery_start_step is None:
            outcome = "injection_not_verified" if self.events else "trigger_not_reached"
        elif self.regrasp_step is None:
            outcome = "no_verified_regrasp"
        else:
            outcome = "regrasp_without_verified_completion"
        report = {
            "case": self.case,
            "rollout_index": self.rollout,
            "native_success": native_success,
            "verified_recovery_success": verified,
            "outcome": outcome,
            "termination_reason": termination,
            "loss_verified": self.recovery_start_step is not None,
            "trigger_position_m": self.trigger_position,
            "trigger_actual_position_m": getattr(self, "trigger_actual_position", None),
            "recovery_start_step": self.recovery_start_step,
            "regrasp_step": self.regrasp_step,
            "regrasp_seconds": (
                None if self.regrasp_step is None else (self.regrasp_step - self.recovery_start_step) * self.env.dt
            ),
            "recovery_seconds": (steps - self.recovery_start_step) * self.env.dt if verified else None,
            "available_recovery_seconds": (
                None if self.recovery_start_step is None else 26 - self.recovery_start_step * self.env.dt
            ),
            "final_slider_position_m": final_position,
            "resumed_travel_m": resumed,
            "steps": steps,
            "events": self.events,
            "scripted_recovery_actions": 0,
        }
        arrays = {k: np.stack([r[k] for r in self.trace]) for k in self.trace[0]} if self.trace else {}
        arrays["time_s"] = np.arange(1, len(self.trace) + 1) * self.env.dt
        if not all(np.isfinite(value).all() for value in arrays.values()):
            report["trace_has_nonfinite"] = True
        np.savez_compressed(self.output_dir / f"contact_trace_{self.rollout:03d}.npz", **arrays)
        (self.output_dir / f"contact_case_{self.rollout:03d}.json").write_text(json.dumps(report, indent=2) + "\n")
        (self.output_dir / f"release_observation_{self.rollout:03d}.json").write_text(
            json.dumps(self.release_observation, indent=2) + "\n"
        )
        print("CONTACT_LOSS_RESULT", json.dumps(report), flush=True)
        return report
