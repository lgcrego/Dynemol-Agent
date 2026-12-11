"""Replay the intervention policy and branch from the first eligible standard boundary."""
import argparse
import json
from pathlib import Path
from .physical_controller import replay


def plan(standard):
    standard = Path(standard).resolve(strict=True)
    adaptive = standard/'adaptive'
    h = json.loads((adaptive/'workflow_history.json').read_text())
    cfg = json.loads((standard/'pilot_config.json').read_text())
    if (cfg['pilot_steps'], cfg['dt_fs'], cfg['maximum_time_ps']) != (100000, .2, 120.):
        raise ValueError('Expected the standard 600,000-step protocol')
    switch = replay(h)
    if switch is None:
        raise ValueError('No eligible intervention boundary in the saved history')
    record = next(r for r in h if r['cumulative_time_ps'] == switch['switch_time_ps'])
    name = record['relative_directory']
    if Path(name).name != name:
        raise ValueError('Invalid stage directory')
    return switch, adaptive/name, adaptive/'automatic_calibration.json', cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--standard', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    standard = a.standard.resolve(strict=True)
    output = a.output.resolve()
    if output.exists() or standard in output.parents:
        raise ValueError('Choose a new output directory outside the original standard regime')
    switch, source, calibration, cfg = plan(standard)
    print(json.dumps(dict(switch, restart_from=str(source)), indent=2), flush=True)
    from .pilot_workflow import run_pilot
    from .controller_lag import LagPolicy
    from .adaptive_workflow import dump
    fine = run_pilot(source, output, restart=True, forcefield_names=cfg['forcefield_names'],
                     launcher=cfg['launcher'], pilot_ps=5., maximum_time_ps=switch['fine_budget_ps'],
                     dt_fs=.1, thermostat_ps=.1, barostat_ps=.1, log_step_override=200,
                     frame_step_override=1000, calibration_path=calibration,
                     lag_policy=LagPolicy(short_ps=2.5, normal_ps=5., long_ps=10.), dry_run=a.dry_run)
    if not a.dry_run:
        history = json.loads((output/'adaptive/workflow_history.json').read_text())
        used = 50000+sum(r['steps'] for r in history)
        if used > switch['remaining_steps']:
            raise RuntimeError('Fine step budget exceeded')
        dump(output/'physical_intervention.json', dict(switch, restart_from=str(source)))
        dump(output/'branch_summary.json', dict(switch=switch, fine=fine, fine_steps=used,
             total_steps=switch['standard_steps']+used, final_time_ps=switch['switch_time_ps']+fine['final_time_ps']))


if __name__ == '__main__':
    main()
