"""Run two short real MD segments to validate the new agent restart interface.

This is an opt-in runtime smoke test, not a unit test or a continuity proof.
It never modifies the source simulation or existing destination directories.
"""
import argparse
from pathlib import Path

from dynemol_agent.continuation import prepare_continuation
from dynemol_agent.dynemol import (run, COORDS_INPUT, COORDS_OUTPUT,
                           requires_coordinate_restart, inspect_coordinate_restart)
from dynemol_agent.run_validation import check_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restart-from', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--forcefield', nargs='+', default=['input.prm', 'ACN.psf'])
    parser.add_argument('--launcher', default=None)
    args = parser.parse_args()
    source = args.restart_from.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    if requires_coordinate_restart(source):
        raise ValueError('For this smoke test, choose the original PDB-only Test 26 seed')
    if any(Path(name).name != name for name in args.forcefield):
        raise ValueError('Force-field arguments must be basenames')
    checked = check_run(source)
    if not checked.ok:
        raise RuntimeError('Source validation: ' + '; '.join(checked.errors))
    changes = dict(thermal_relaxation_time=.1, pressure_relaxation_time=.05,
                   mm_log_step=100, mm_frame_step=1000)
    for stage in ('stage_01_pdb', 'stage_02_binary'):
        path = output / stage
        prep = prepare_continuation(source, path, [source/n for n in args.forcefield],
                                    duration_ps=1., steps=5000, updates=changes,
                                    system_kind='periodic')
        for warning in prep.warnings:
            print('WARNING:', warning, flush=True)
        if stage == 'stage_02_binary':
            if (path/COORDS_INPUT).read_bytes() != (source/COORDS_OUTPUT).read_bytes():
                raise RuntimeError('Binary transfer is not byte-for-byte identical')
            print('Binary transfer: PASS', flush=True)
        print('Executing', path, flush=True)
        run(path, launcher=args.launcher)
        checked = check_run(path)
        for warning in checked.warnings:
            print('WARNING:', warning, flush=True)
        if not checked.ok:
            raise RuntimeError('Run validation: ' + '; '.join(checked.errors))
        meta = inspect_coordinate_restart(path/COORDS_OUTPUT, expected_step=5000)
        print('PASS:', stage, meta, flush=True)
        source = path
    print('PASS: both MD stages completed and binary restart was transferred', flush=True)


if __name__ == '__main__':
    main()
