"""Standard thermalization; thermal stagnation is advisory, never an automatic switch."""
import argparse
import json
from pathlib import Path
from .physical_controller import diagnose
from .workflow_reporting import print_final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', type=Path, help='Audit a standard-regime adaptive history only')
    p.add_argument('--restart-from', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--forcefield', nargs='+', default=['input.prm','ACN.psf'])
    p.add_argument('--launcher', default='~/bin/run-SN.sh')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.replay:
        if a.restart_from or a.output or a.dry_run:
            p.error('--replay is standalone')
        h = json.loads(a.replay.read_text())
        print(json.dumps([d for i in range(len(h)) if (d := diagnose(h[:i+1])) is not None], indent=2))
        return
    if not a.restart_from or not a.output:
        p.error('Provide --restart-from and --output')
    from .pilot_workflow import run_pilot
    from .adaptive_workflow import dump
    root = a.output.resolve()
    if root.exists():
        raise FileExistsError(root)
    common = dict(restart=True, forcefield_names=a.forcefield, launcher=a.launcher,
                  thermostat_ps=.1, frame_step_override=1000, dry_run=a.dry_run)
    standard = run_pilot(a.restart_from, root/'standard', pilot_ps=20.,
                         maximum_time_ps=120., dt_fs=.2, barostat_ps=.05,
                         log_step_override=100, **common)
    if a.dry_run:
        print('Standard pilot: 20 ps | dt: 0.2 fs | maximum budget: 600,000 steps')
        for warning in standard.get('preparation_warnings', []):
            print('Warning: '+warning)
        print('Thermal stagnation is advisory; no automatic fine-mode transition.')
        return
    h = json.loads((root/'standard/adaptive/workflow_history.json').read_text())
    used = 100000+sum(r['steps'] for r in h)
    result = dict(standard=standard, total_steps=used, maximum_steps=600000,
                  final_time_ps=standard['final_time_ps'], decision=standard['decision'],
                  last_directory=standard['last_directory'])
    dump(root/'final_decision.json', result)
    print_final(result)


if __name__ == '__main__':
    main()
