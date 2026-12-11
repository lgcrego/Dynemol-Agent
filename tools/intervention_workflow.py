"""Prescribed NPT intervention; restart the assessment in the new regime.

The prior calibration supplies provisional scales only, not historical data.
No online recalibration or automatic physical parameter selection is attempted.
"""
import argparse
import json
from .pilot_workflow import run_pilot
from .controller_lag import LagPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--restart-from', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--calibration-file', required=True)
    p.add_argument('--forcefield', nargs='+', required=True)
    p.add_argument('--maximum-time-ps', type=float, default=22.5)
    p.add_argument('--launcher', default='~/bin/run-SN.sh')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    result = run_pilot(a.restart_from, a.output, restart=True,
        forcefield_names=a.forcefield, pilot_ps=5.,
        maximum_time_ps=a.maximum_time_ps, launcher=a.launcher,
        assessment_window_ps=20., calibration_window_ps=20.,
        dt_fs=.1, thermostat_ps=.1, barostat_ps=.1,
        log_step_override=200, frame_step_override=1000,
        lag_policy=LagPolicy(short_ps=2.5, normal_ps=5., long_ps=10.),
        calibration_path=a.calibration_file, dry_run=a.dry_run)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
