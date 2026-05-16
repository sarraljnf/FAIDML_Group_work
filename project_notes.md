# Project Verification Notes

This file contains empirical findings and verification results for the FAIML Reinforcement Learning project.

## Task 1: Gym Hopper Environment
- **State Space:** Continuous (Box(-inf, inf, (11,), float64)).
- **Action Space:** Continuous (Box(-1.0, 1.0, (3,), float32)).
- **Link Masses (Hopper-v4):**
  - Torso: ~3.665 kg
  - Thigh: ~4.058 kg
  - Leg: ~2.781 kg
  - Foot: ~5.316 kg

## Task 5: PandaPush Environment
- **Source Domain Mass:** 1.0 kg (Object "cube").
- **Target Domain Mass:** 5.0 kg (Object "cube").
- **Reality Gap:** +4.0 kg shift from source to target.

## Task 6: Domain Randomization Implementation
- **UDR:** Implemented in `rand_wrapper.py`. Samples mass uniformly from [mass_min, mass_max].
- **ADR:** Implemented in `rand_wrapper.py`. Adaptively expands the mass range based on a success rate threshold (0.8 to expand, 0.4 to contract).
- **CLI Support:** Added --mass-min and --mass-max to `train_sb3.py` for easy experimentation.

## Missing Components / Next Steps for User
1. **Guiding Questions:** Answers to the analytical questions in Tasks 2, 3, 4, and 5 should be drafted in the final report based on training logs and the findings above.
2. **Cross-Domain Evaluation:** Run `eval_sb3.py` with models trained on source/UDR/ADR and test on the `target` environment to fill the results table.
3. **Training Logs:** Ensure `logs/` directory is populated with results for the final comparison plots.
