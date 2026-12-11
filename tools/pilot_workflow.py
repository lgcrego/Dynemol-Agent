"""Run a pilot from prepared inputs, then the unchanged adaptive NPT workflow.

The new workflow clock starts at zero. No source workflow history or prior
noise calibration is read. The pilot and adaptive runs share one time budget.
The installed Dynemol must implement the intended COM-only thermostat.
"""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .adaptive_workflow import run_adaptive, segment_steps, dump, AVG_PS
from .continuation import _read_card, _real, prepare_continuation
from .dynemol import prepare_run, run
from .run_validation import check_run
from .analysis import summarize_stage
from .workflow_history import save_history, update_stage, timestamp
from .controller import Policy
from .controller_lag import LagPolicy
from .adaptive_workflow import read_calibration
from .workflow_reporting import print_final

SEED_STAGE = 'stage_00_pilot'


def run_pilot(source, output, *, forcefield_names, restart=False,
              pilot_ps=20., maximum_time_ps=120., launcher='~/bin/run-SN.sh',
              assessment_window_ps=20., calibration_window_ps=20., dry_run=False,
              dt_fs=None, thermostat_ps=None, barostat_ps=None,
              log_step_override=None, frame_step_override=None,
              lag_policy=LagPolicy(), calibration_path=None, boundary_hook=None):
    """Source is a prepared input directory or, explicitly, one completed run.

    Restart mode reads only the completed run's native files, not its history.
    Pilot and adaptive histories are kept separate to preserve existing APIs.
    """
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if not source.is_dir() or output.exists() or source in output.parents:
        raise ValueError('Choose a new output directory outside the input directory')
    launcher = Path(launcher).expanduser().resolve(strict=True)
    if not launcher.is_file():
        raise ValueError('Launcher must be a file')
    policy = Policy(maximum_time_ps=maximum_time_ps, continuation_ps=lag_policy.normal_ps)
    if calibration_path is not None:
        calibration_path = Path(calibration_path).expanduser().resolve(strict=True)
        read_calibration(calibration_path)
    if (not all(math.isfinite(v) for v in (pilot_ps, calibration_window_ps, assessment_window_ps))
            or calibration_window_ps < 20 or assessment_window_ps < 5
            or (calibration_path is None and pilot_ps < max(calibration_window_ps, assessment_window_ps))
            or pilot_ps <= 0
            or pilot_ps > policy.maximum_time_ps):
        raise ValueError('Pilot must cover both assessment and calibration windows within budget')
    for value in (pilot_ps, calibration_window_ps):
        if not math.isclose(value/AVG_PS, round(value/AVG_PS), rel_tol=0, abs_tol=1e-9):
            raise ValueError('Pilot and calibration window must align with 0.5 ps blocks')
    names = tuple(forcefield_names)
    if not names or len(set(names)) != len(names) or any(Path(n).name != n for n in names):
        raise ValueError('Supply unique force-field basenames')
    ff = [source/n for n in names]
    if any(not f.is_file() for f in ff):
        raise FileNotFoundError('Missing force-field input')
    card_path = source/'card.inpt'
    card = _read_card(card_path)
    if (card.get('driver') != 'MM_Dynamics' or card.get('driver_mm', 'MM_Dynamics') != 'MM_Dynamics'
            or card.get('file_type') != 'structure' or card.get('file_format') != 'pdb'
            or card.get('thermostat') != 'Berendsen'
            or (_real(card['temperature']), _real(card['pressure'])) != (300., 1.)):
        raise ValueError('Pilot currently supports the validated classical Berendsen NPT 300 K / 1 atm workflow')
    old_steps = int(card['n_t'])
    if old_steps <= 0:
        raise ValueError('Invalid input n_t')
    dt = 1000*(_real(card['t_f'])-_real(card.get('t_i', '0')))/old_steps
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid input timestep')
    log_step, frame_step = int(card['mm_log_step']), int(card['mm_frame_step'])
    old_dt = dt
    dt = dt if dt_fs is None else _real(dt_fs)
    if dt <= 0:
        raise ValueError('Integration timestep must be positive')
    changes = {}
    for key, value in (('thermal_relaxation_time', thermostat_ps),
                       ('pressure_relaxation_time', barostat_ps)):
        if value is not None:
            value = _real(value)
            if value <= 0:
                raise ValueError('Relaxation times must be positive')
            changes[key] = value
    if log_step_override is not None:
        log_step = log_step_override
        changes['mm_log_step'] = log_step
    if frame_step_override is not None:
        frame_step = frame_step_override
        changes['mm_frame_step'] = frame_step
    steps = segment_steps(pilot_ps, dt, log_step, frame_step)
    # Preflight all possible controller lags, not just the initial pilot.
    for lag in (lag_policy.short_ps, lag_policy.normal_ps, lag_policy.long_ps):
        segment_steps(lag, dt, log_step, frame_step)
    if restart:
        checked = check_run(source)
        if not checked.ok:
            raise RuntimeError('Restart input validation: '+'; '.join(checked.errors))

    def prepare(path):
        if restart:
            return prepare_continuation(source, path, ff, duration_ps=pilot_ps,
                                        steps=steps, updates=changes, system_kind='periodic')
        return prepare_run(path, source/'input.pdb', ff, card_path,
                           updates=dict(t_i='0.d0', t_f=format(pilot_ps, '.16g'),
                                        n_t=steps, read_velocities=True, **changes),
                           velocities=source/'velocity_MM.inpt', system_kind='periodic')

    config = dict(source=str(source), input_mode='restart' if restart else 'prepared',
                  time_origin_ps=0., pilot_ps=pilot_ps, pilot_steps=steps, dt_fs=dt,
                  maximum_time_ps=maximum_time_ps, calibration_window_ps=calibration_window_ps,
                  assessment_window_ps=assessment_window_ps, forcefield_names=list(names),
                  launcher=str(launcher), pilot_directory='pilot/'+SEED_STAGE,
                  adaptive_directory='adaptive', source_dt_fs=old_dt,
                  physical_updates=changes, log_step=log_step, frame_step=frame_step,
                  lag_policy=dict(short_ps=lag_policy.short_ps, normal_ps=lag_policy.normal_ps,
                                  long_ps=lag_policy.long_ps),
                  calibration_mode='external' if calibration_path is not None else 'auto',
                  calibration_path=str(calibration_path) if calibration_path is not None else None)
    if dry_run:
        with TemporaryDirectory(prefix='dynemol-pilot-preflight-') as tmp:
            prep = prepare(Path(tmp)/SEED_STAGE)
            if not prep.ok:
                raise RuntimeError('; '.join(prep.errors))
            config['preparation_warnings'] = list(prep.warnings)
        print('Pilot preparation: PASS (no MD, calibration or output directory)', flush=True)
        return config

    output.mkdir(parents=True, exist_ok=False)
    pilot_root = output/'pilot'
    pilot_root.mkdir()
    path = pilot_root/SEED_STAGE
    dump(output/'pilot_config.json', config)
    record = dict(stage=SEED_STAGE, relative_directory=SEED_STAGE, directory=str(path),
                  status='preparing', start_time_ps=0., duration_ps=pilot_ps,
                  planned_end_time_ps=pilot_ps, steps=steps, dt_fs=dt,
                  previous_directory=str(source), started_at=timestamp())
    history = [record]
    save_history(pilot_root, history)
    phase = 'pilot'
    try:
        prep = prepare(path)
        record['preparation_warnings'] = list(prep.warnings)
        if not prep.ok:
            raise RuntimeError('; '.join(prep.errors))
        record['effective_card'] = (path/'card.inpt').read_text()
        update_stage(pilot_root, history, record, status='running')
        print(f'Running {output.name} pilot: {pilot_ps:g} ps ({steps:,} steps)', flush=True)
        start = perf_counter()
        run(path, launcher=launcher)
        record['md_launcher_elapsed_s'] = perf_counter()-start
        update_stage(pilot_root, history, record, status='validating')
        checked = check_run(path)
        record['execution_warnings'] = list(checked.warnings)
        record['execution_errors'] = list(checked.errors)
        if not checked.ok:
            raise RuntimeError('; '.join(checked.errors))
        record['analysis'] = summarize_stage(path, dt, system_kind='periodic')
        update_stage(pilot_root, history, record, status='completed',
                     simulation_validated=True, cumulative_time_ps=pilot_ps,
                     completed_at=timestamp())
        phase = 'adaptive'
        # The existing workflow validates thermal metadata and observations,
        # calibrates from this pilot only, and may stop at the pilot boundary.
        # Pass the full budget: elapsed time already equals pilot_ps.
        final = run_adaptive(pilot_root, output/'adaptive', seed_stage=SEED_STAGE,
                             forcefield_names=names, maximum_time_ps=maximum_time_ps,
                             launcher=str(launcher), assessment_window_ps=assessment_window_ps,
                             calibration_mode='external' if calibration_path is not None else 'auto',
                             calibration_window_ps=calibration_window_ps,
                             calibration_path=calibration_path, lag_policy=lag_policy,
                             **({"boundary_hook": boundary_hook} if boundary_hook is not None else {}))
        result = dict(final, pilot_ps=pilot_ps,
                      continuation_ps=final['final_time_ps']-pilot_ps,
                      maximum_time_ps=maximum_time_ps)
        dump(output/'final_decision.json', result)
        return result
    except (Exception, KeyboardInterrupt) as exc:
        status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        if phase == 'pilot':
            update_stage(pilot_root, history, record, status=status,
                         failed_phase=record['status'], error=str(exc), ended_at=timestamp())
        dump(output/'failure.json', dict(status=status, phase=phase, error=str(exc),
                                         ended_at=timestamp()))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--input-dir', help='Prepared card.inpt, input.pdb, velocity_MM.inpt and force fields')
    sources.add_argument('--restart-from', help='Completed native MD segment; no history required')
    p.add_argument('--output', required=True)
    p.add_argument('--forcefield', nargs='+', required=True)
    p.add_argument('--pilot-ps', type=float, default=20.)
    p.add_argument('--maximum-time-ps', type=float, default=120.)
    p.add_argument('--assessment-window-ps', type=float, default=20.)
    p.add_argument('--calibration-window-ps', type=float, default=20.)
    p.add_argument('--launcher', default='~/bin/run-SN.sh')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    result = run_pilot(a.restart_from or a.input_dir, a.output,
                       restart=a.restart_from is not None, forcefield_names=a.forcefield,
                       pilot_ps=a.pilot_ps, maximum_time_ps=a.maximum_time_ps,
                       launcher=a.launcher, assessment_window_ps=a.assessment_window_ps,
                       calibration_window_ps=a.calibration_window_ps, dry_run=a.dry_run)
    if a.dry_run:
        print(f"Pilot: {result['pilot_ps']:g} ps ({result['pilot_steps']:,} steps), dt = {result['dt_fs']:g} fs", flush=True)
        for warning in result.get('preparation_warnings', []):
            print('Warning: '+warning, flush=True)
    else:
        print_final(result)


if __name__ == '__main__':
    main()
