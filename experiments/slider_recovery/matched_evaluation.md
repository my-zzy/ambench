# PushSlider contact-loss recovery

The wrist-camera baseline used 100 ordinary demonstrations and 20,000 full-parameter π₀ updates. Checkpoint 19999 supplied the weights for a further 5,000 updates. The recovery mixture retained each ordinary demonstration once and each of the 24 recovery segments six times. The optimizer was restarted and normalization statistics came from the ordinary baseline.

The 25% trigger belongs to evaluation. The teacher collected at 15%, 45% and 75% slider travel. Use the collector with `--balanced-recovery --rendering_mode balanced`, `training_cases.json`, and two cases per batch. Name the twelve batch folders `batch_00` through `batch_11`. In the data environment, run `prepare_recovery_data.py --normal-dataset NORMAL --recovery-root BATCH_PARENT --work-dir RUN`. It exports the wrist images, checks terminal records, and builds the training mixture.

Use the OpenPI train module with `--variant pushslider --finetune-mode full`. For the baseline use the normal dataset and pretrained π₀. For continuation, use the mixed dataset, the baseline checkpoint, and the learning rates and save interval in `recovery_recipe.json`. Supply the baseline normalization statistics for the mixture.

The simulator evaluator is `python -m ambench_learn.policies.pi.eval_contact_loss`. Use `matched_evaluation_cases.json` with `--contact-loss-cases`. Eight matched trials recovered 0/8 before fine-tuning and 8/8 afterward. The fine-tuned policy also completed 4/4 ordinary trials. These counts describe the tested cases in the fixed scene.
