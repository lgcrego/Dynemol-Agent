# Test inventory

All paths below are under `tests/` except the archived group (`legacy_tests/`). Unit tests are discovered automatically; standalone scripts are not. Dataset-dependent tests require historical data, and runtime validation requires the local Dynemol environment. The workflow-history regression writes a historical simulation path: run in a disposable copy.

## Automated unit tests

- `test_advisory_policy.py`
- `test_agent_restart.py`
- `test_charge_normalization.py`
- `test_controller_lag_regression.py`
- `test_frcmod_diagnostics.py`
- `test_improper_export.py`
- `test_intervention_workflow.py`
- `test_liquid_workflow.py`
- `test_multiscale_controller.py`
- `test_physical_controller.py`
- `test_pilot_workflow.py`
- `test_relaxation_analysis.py`
- `test_resume_workflow.py`
- `test_statistical_reporting.py`
- `test_workflow_reporting_and_duration.py`

## Standalone regression scripts

- `test_adaptive_workflow.py`
- `test_automatic_calibration.py`
- `test_controller.py`
- `test_controller_lag.py`
- `test_controller_trends.py`
- `test_extended_equilibration.py`
- `test_kalman.py`
- `test_kalman_adaptive.py`
- `test_kalman_diagnostics.py`
- `test_kalman_noise.py`
- `test_kalman_replay.py`
- `test_rolling_assessment.py`
- `test_temperature_dynamics.py`
- `test_workflow_history.py`

## Dataset-dependent tests

- `test_kalman_analysis.py`
- `test_thermal.py`
- `test_thermal_analysis.py`
- `test_visualization.py`

## Diagnostic CLI scripts

- `test_analysis.py`
- `test_card_validation.py`
- `test_check_run.py`
- `test_equilibration.py`

## Scientific validation and protocol preparation

- `prepare_thermostat_study.py`
- `validate_agent_restart_runtime.py`
- `validate_improper_forces.py`
- `validate_restart_continuity.py`

## Archived historical scripts

- `test26_adaptive_lag.py`
- `test26_assessment.py`
- `test26_controller.py`
- `test26_controller_trends.py`
- `test_acn_system.py`
- `test_ambertools.py`
- `test_antechamber_prep.py`
- `test_butane.py`
- `test_butane_ff.py`
- `test_butane_torsion.py`
- `test_continuation.py`
- `test_distorted_acn.py`
- `test_dynemol.py`
- `test_dynemol_ff.py`
- `test_full_thermalization.py`
- `test_packmol.py`
- `test_parmed.py`
- `test_pdb_utils.py`
- `test_periodic_workflow.py`
- `test_prepare_run.py`
- `test_single_acn.py`
- `test_two_acn.py`
- `test_workflow.py`
- `test_workflow_failure.py`
- `test_write_card.py`
