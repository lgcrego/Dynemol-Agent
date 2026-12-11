# Multiscale thermalization controller — v1

Python-only update based on the uploaded `agent_python.tar.gz` and the corrected relaxation-history module. No Dynemol Fortran files, physical parameters, convergence tolerances, integration grids, or automatic budget extensions are changed. No MD was run during development.

## Install and test

From the Dynemol-Agent root, back up `tools/` and `tests/`, then extract the update:

```bash
unzip -o multiscale_controller_update.zip
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_multiscale_controller.py' -v
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_relaxation_analysis.py' -v
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_resume_workflow.py' -v
OPENBLAS_NUM_THREADS=1 python3 -m tools.validate_relaxation_histories simulations --output replay_integrated.json
```

The normal `liquid_workflow thermalize` and explicit `resume_workflow` commands are unchanged. NumPy and SciPy are required for the long-term diagnostic; if the diagnostic is unavailable at runtime, that failure is recorded, and the controller falls back to local directional evidence (or the normal lag if unresolved).

## Decision hierarchy

1. Existing numerical/thermal validation and raw-density bounds retain authority.
2. Existing conventional screening determines termination. A diagnostic never substitutes for a screening pass.
3. The 5 ps Kalman trend is preserved unchanged in `trends`. The independent 20/40 ps multiscale analysis is recorded in `relaxation_analysis`. A local departure prompts a short reassessment, even if the longer trend is approaching. Before a long-term trend is resolved, local approaching/near-target evidence can guide timing; a local stagnation label alone is treated as undetermined for scheduling.
4. Only failed conventional criteria influence lag selection. The shortest requested lag among them wins. Insufficient statistical duration retains the exact missing-history rule. Standard-mode lag durations are 5/10/20 ps (fine: 2.5/5/10 ps). Far (>20 K) approaching or slowly approaching requests a long lag; close approaching requests a short lag, close slowly approaching requests a normal lag. Departing requests short; stagnating, undetermined and near target request normal. The existing full-segment budget check is unchanged, so a budget stop may leave some unused budget if the selected full segment does not fit.
5. Accepted exponential fits give advisory time/step estimates to the temperature band, not the full equilibrium time. The estimate of budget shortfall is relative to the remaining authorized budget. Neither quantity changes the segment duration, automatically increases the budget, nor triggers intervention. The current regression parameters/acceptance criteria are unchanged.

Long-term stagnation must be resolved for new records before the old persistent-imbalance advisory can be emitted. The advisory remains noninterventional. Legacy audits and the explicitly invoked legacy branch planner remain available. No autonomous fine-mode switch is introduced.

## History and resume

New adaptive stage summaries use 0.5 ps blocks when the duration is on that grid. The existing analysis coarsens these to the widest block in the pilot/legacy history (normally 4 ps in standard mode and 1 ps in fine mode). This prevents changes between supported segment lengths from cutting through a coarser historical block. Off-grid custom durations fall back to the original five-block summary; unsupported historical block alignments can reset the contiguous analysis suffix. Conventional rolling assessment still uses its original raw samples and five blocks. Existing saved histories are not rewritten.

Seed diagnostics are saved in `adaptive_config.json` under `seed_relaxation`. Adaptive diagnostics are saved under `relaxation_analysis` in each completed history record. A budget extension records its new boundary diagnostic in the resume archive. The raw assessment and Kalman trends, checkpoint restoration, restart data checks, and explicit authorization remain unchanged. Updated code uses the new policy for future decisions, even when resuming an older history. Stop-validation decisions take precedence over diagnostics.

## Validation performed

- 18 new controller tests, 14 existing relaxation tests, and 4 resume tests passed.
- Standalone adaptive workflow component checks (streaming filter equivalence, checkpoint restoration, integration/output grids, calibration validation, and untargeted observable reporting) passed.
- Full discovery: 115 tests, 101 successful, 14 errors. Identical 14 error identities occurred in the 97-test baseline; missing ParmEd and molecular/simulation fixtures prevented those tests in the development environment. No new failures.
- All 92 recorded decision boundaries in eight regimes of five species were replayed. The supplied five-regime extended replay matches classifications, block counts and relaxation estimates to numerical precision. Legacy directory discovery now includes Tests 33/34.
- Scheduling-only shadow audit: 80 boundaries with archived assessments and usable density means, 12 revised lag recommendations, all five conventional screening passes preserved. The audit is conditional on the archived validation, using density means as stand-ins for unavailable raw extrema and a large audit-only budget. It does not validate alternate trajectory outcomes or actual computational savings. Budget limits and numerical guard logic were separately unit-tested. The shadow audit JSON reports both legacy and revised recommendations, not actual revised simulation results.
- Test 40 is complete; do not rerun it for installation. Prospective live testing of the integrated controller on a new molecular system remains necessary before claiming efficiency or general predictive accuracy.
