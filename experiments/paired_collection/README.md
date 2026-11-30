# Paired wrist and base collection

The nine accepted production exports contain 900 demonstrations and 376,392 frames at 30 Hz. The five pilot episodes per task are separate. The manifest records source directories, seeds, time limits, frame counts and export report checksums for both splits. Episode indices in each production export run from 0 through 99.

Run the paired recorder in the Isaac Lab environment. For each task, use its manifest name plus `-Am-FAHexa-Abs-PID-Direct-v0`, its prompt, seed and time limit. Use `--headless --rendering_mode balanced --camera_fps 120 --camera_names ee_camera base_camera --num_envs 2 --step_hz 100000 --state_keys ee_pos ee_quat gripper_width`. Supply `--num_demos 5 --max_attempted_episodes 6` for pilots and `--num_demos 100` for production. The recorder is `scripts/data/record_paired_demos.py`.

Validate the native LeRobot dataset, then run `scripts/data/export_lerobot_to_openpi.py` with `--target_hz 30 --preserve_terminal`, the task prompt and both camera features. Run `audit_export.py --dataset EXPORT --prompt "TASK PROMPT" --output REPORT` with access to the original source dataset. The audit compares every action and state, the terminal frame, and three synchronized RGB pairs per episode.

WipeWindow used its own retry. FrameAssembly and TossBall used a later retry together. For NDT, eight sampled base-camera frames showed little contrast near the wall. The dedicated review tool produces a candidate report for inspection. The accepted decision and the reviewed image hashes are in the manifest.
