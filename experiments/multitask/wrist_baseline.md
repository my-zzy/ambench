# Three-task wrist-camera baseline

PressButton, PushSlider and PullLever contributed 100 ordinary demonstrations each. The 30 Hz merged dataset contains 81,611 frames. Run `prepare_wrist_baseline.py --slider-run SLIDER_RUN --other-contact-run CONTACT_RUN --work-dir RUN` with the audited source run folders. It verifies each merged episode against the source.

Use the OpenPI statistics and train modules with the multitask variant, dataset `my-zzy/ambench_contact3_30hz_v1` and the settings in `wrist_baseline_recipe.json`. The completed run used one GPU, batch 32 and 20,000 full-parameter updates from π₀ base.

| Task | Checkpoint 12000 | Final checkpoint 19999 |
|---|---:|---:|
| PressButton | 2/2 | 4/4 |
| PushSlider | 0/2 | 0/4 |
| PullLever | 2/2 | 4/4 |

All trials used ordinary task conditions. In each final PushSlider trial the robot engaged the slider and timed out before completing the push. The final result is 8 successes across 12 trials.
