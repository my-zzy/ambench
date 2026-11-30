# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Scripted policy for a target-relative ball throw."""

import isaaclab.utils.math as math_utils
import torch

from .base import BasePolicy, Waypoint


class TossBallPolicy(BasePolicy):
    """Translate a repeatable throwing arc to the randomized bin position.

    Throw duration and displacement jointly determine the ball's landing range.
    Keep those coupled while retaining the environment's bin randomization.
    """

    def generate_trajectory(self, obs, env_id: int = 0) -> None:
        """Align with the bin, load the arm, and release during the forward swing."""
        target_pos = obs["policy"][env_id]["target_pos"]
        initial_pos = self._ee_pos_init_local[env_id]
        identity_quat = self.identity_quat()
        zero = torch.zeros(1, device=self.device)
        move_quat = math_utils.quat_from_euler_xyz(zero, torch.tensor([torch.pi / 5.0], device=self.device), zero)[0]
        load_quat = math_utils.quat_from_euler_xyz(zero, torch.tensor([torch.pi / 3.0], device=self.device), zero)[0]

        # All positions use the bin's x/y and the robot's reset height. The release
        # stays behind the bin so the ball travels freely into it after opening.
        positions = initial_pos.repeat(5, 1)
        positions[:, 0] = target_pos[0] + torch.tensor([-2.55, -2.20, -2.125, -1.45, -1.45], device=self.device)
        positions[:, 1] = target_pos[1]
        positions[:, 2] += torch.tensor([0.0, 0.0, -0.11, 0.13, -0.11], device=self.device)
        aligned_pos, forward_pos, loaded_pos, release_pos, follow_pos = positions
        pre_release_pos = loaded_pos + 0.42 * (release_pos - loaded_pos)

        self.waypoints = [
            Waypoint(t=0, xyz=initial_pos, quat=identity_quat, gripper=-1.0),
            Waypoint(t=120, xyz=initial_pos, quat=move_quat, gripper=-1.0),
            Waypoint(t=260, xyz=aligned_pos, quat=move_quat, gripper=-1.0),
            Waypoint(t=405, xyz=forward_pos, quat=move_quat, gripper=-1.0),
            Waypoint(t=430, xyz=loaded_pos, quat=load_quat, gripper=-1.0),
            Waypoint(t=510, xyz=loaded_pos, quat=load_quat, gripper=-1.0),
            Waypoint(t=520, xyz=pre_release_pos, quat=identity_quat, gripper=-1.0),
            Waypoint(t=530, xyz=release_pos, quat=identity_quat, gripper=1.0),
            Waypoint(t=800, xyz=follow_pos, quat=load_quat, gripper=1.0),
        ]
        self._log_trajectory_summary(f"target_pos={target_pos}")
