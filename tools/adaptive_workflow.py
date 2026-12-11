"""Sequential adaptive continuation of a validated molecular Berendsen NPT run.

Only segment duration changes. Optional seed-local calibration; no online
recalibration, background MD, plotting,
or automatic recovery of interrupted invocations. Checkpoints contain the
adaptive filter state used by the explicit budget-stop resume workflow.
"""
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import argparse
import json
import math
import numpy as np

from .kalman_adaptive import AdaptiveTrend, Adaptation
from .kalman_replay import aggregate, write_csv
from .workflow_reporting import print_decision
from .physical_controller import diagnose
from .multiscale_controller import choose, print_relaxation, summary_block_count
from .controller import Policy
from .controller_lag import decide_adaptive, LagPolicy
from .controller_trends import TrendHistory
from .workflow_history import save_history, update_stage, timestamp

COLUMNS = ('temperature_com_K', 'temperature_internal_K', 'density_g_cm3',
           'pressure_atm', 'potential_eV_per_molecule')
AVG_PS = 0.5
L_PS = 5.0


def read_calibration(path):
    """Read the existing diagonal 0.5 ps, L=5 ps calibration, never refit it."""
    summary = json.loads(Path(path).read_text())
    if tuple(summary['columns']) != COLUMNS or summary.get('observation_covariance') != 'diagonal':
        raise ValueError('Expected the validated diagonal calibration and column order')
    runs = [r for r in summary['runs'] if r['name'] == 'adaptive_avg_0.5ps_L_5ps']
    if len(runs) != 1:
        raise ValueError('Expected exactly one matching calibration run')
    row = runs[0]
    ref, scale, R = (np.asarray(row[k], float) for k in ('reference', 'scale', 'normalized_R'))
    if (ref.shape != (5,) or scale.shape != (5,) or R.shape != (5, 5)
            or not np.isfinite(ref).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0) or not np.allclose(R, np.eye(5), rtol=0, atol=1e-7)):
        raise ValueError('Invalid diagonal calibration')
    return ref, scale, R, Adaptation(**summary['settings'])


def automatic_calibration(data, window_ps=20.):
    """Fit fixed diagonal R from the final complete seed-stage blocks.

    Called only after the seed has completed. This is a provisional noise
    model, not evidence of equilibrium or independent validation.
    """
    from .kalman_noise import characterize
    if tuple(data.columns) != COLUMNS or len(data.stage_names) != 1:
        raise ValueError('Automatic calibration requires one validated seed stage')
    if not np.isfinite(window_ps) or window_ps < 20:
        raise ValueError('Calibration window must be at least 20 ps (40 blocks)')
    blocks = round(window_ps/AVG_PS)
    if not math.isclose(blocks*AVG_PS, window_ps, rel_tol=0, abs_tol=1e-9):
        raise ValueError('Calibration window must be a multiple of 0.5 ps')
    b = aggregate(data, AVG_PS)
    if b['partial'].any() or len(b['time']) < blocks:
        raise ValueError('Seed needs a complete calibration window and aligned 0.5 ps blocks')
    n = int(b['counts'][-1])*blocks
    t, z = data.time_ps[-n:], data.values[-n:]
    if np.any(np.ptp(z, axis=0) == 0):
        raise ValueError('Constant seed observable: cannot estimate noise')
    r = characterize(t, z, tail_fraction=1., block_durations=(AVG_PS,))
    if len(r['blocks']) != 1 or r['blocks'][0]['count'] != blocks:
        raise ValueError('Invalid calibration block count')
    block = r['blocks'][0]
    scale = np.sqrt(np.diag(block['covariance']))
    ref = r['mean']
    numerical_floor = 32*np.finfo(float).eps*np.max(np.abs(z), axis=0)
    if not np.isfinite(scale).all() or np.any(scale <= numerical_floor):
        raise ValueError('Invalid calibration scale: unresolved or nonfinite variance')
    settings = Adaptation()
    lag1 = [float(v) if np.isfinite(v) else None for v in block['lag1_correlation']]
    summary = dict(mode='automatic_seed_tail', columns=list(COLUMNS),
                   observation_covariance='diagonal', settings=asdict(settings),
                   seed_stage=data.stage_names[0], window_ps=window_ps,
                   first_sample_ps=float(t[0]), last_sample_ps=float(t[-1]),
                   samples=n, blocks=blocks, block_lag1=lag1,
                   residual_slope=r['slope'].tolist(),
                   residual_tau_ps=r['tau_ps'].tolist(),
                   tau_truncated=r['tau_truncated'],
                   q_physical=(3*scale**2/L_PS**3).tolist(),
                   warnings=['Provisional fixed R; seed must represent continuation dynamics.',
                             'Correlated blocks and residual physical trends may affect calibration.'],
                   runs=[dict(name='adaptive_avg_0.5ps_L_5ps', reference=ref.tolist(),
                              scale=scale.tolist(), normalized_R=np.eye(5).tolist())])
    return (ref, scale, np.eye(5), settings), summary


class StreamingTrend:
    """Reuse AdaptiveTrend, keeping one state across all completed segments."""
    def __init__(self, calibration):
        self.ref, self.scale, self.R, self.settings = calibration
        self.engine = None
        self.base_q = np.full(5, 3/L_PS**3)

    def process(self, data):
        b = aggregate(data, AVG_PS)
        states, sds, white, nis = [], [], [], []
        used, following, scores = [], [], []
        start = perf_counter()
        for t, z in zip(b['time'], b['values']):
            zn = (z-self.ref)/self.scale
            if self.engine is None:
                P = np.zeros((10, 10)); P[:5,:5] = self.R
                P[5:,5:] = np.eye(5)/L_PS**2
                self.engine = AdaptiveTrend(t, zn, np.zeros(5), P, self.base_q,
                                            self.R, self.settings)
                white.append(np.full(5, np.nan)); nis.append(np.nan)
                used.append(self.engine.q.copy())
                following.append(self.engine.q.copy()); scores.append(self.engine.score.copy())
            else:
                r = self.engine.step(t, zn)
                white.append(np.linalg.solve(np.linalg.cholesky(r['innovation_covariance']),
                                             r['innovation']))
                nis.append(r['nis'])
                used.append(r['q_used']); following.append(r['q_next']); scores.append(r['score'])
            states.append(self.engine.filter.state)
            sds.append(np.sqrt(np.maximum(0, np.diag(self.engine.filter.covariance))))
        x, sd = np.asarray(states), np.asarray(sds)
        return b, dict(levels=x[:,:5]*self.scale+self.ref, rates=x[:,5:]*self.scale,
                       level_sd=sd[:,:5]*self.scale, rate_sd=sd[:,5:]*self.scale,
                       whitened=np.asarray(white), nis=np.asarray(nis),
                        q_used=np.asarray(used), q_next=np.asarray(following), score=np.asarray(scores),
                       elapsed_s=perf_counter()-start)

    def checkpoint(self):
        e = self.engine
        return dict(time_ps=e.filter.time, state=e.filter.state.tolist(),
                    covariance=e.filter.covariance.tolist(),
                    log_multiplier=e.log_multiplier.tolist(), score=e.score.tolist(),
                    base_q=e.base_q.tolist(), reference=self.ref.tolist(),
                    scale=self.scale.tolist(), R=self.R.tolist(),
                    settings=asdict(self.settings), averaging_ps=AVG_PS, L_ps=L_PS)

    @classmethod
    def from_checkpoint(cls, c):
        obj = cls((np.asarray(c['reference']), np.asarray(c['scale']),
                   np.asarray(c['R']), Adaptation(**c['settings'])))
        if c['averaging_ps'] != AVG_PS or c['L_ps'] != L_PS or not np.array_equal(c['base_q'], obj.base_q):
            raise ValueError('Checkpoint settings mismatch')
        x = np.asarray(c['state'], float)
        obj.engine = AdaptiveTrend(c['time_ps'], x[:5], x[5:], c['covariance'],
                                   obj.base_q, obj.R, obj.settings)
        obj.engine.log_multiplier = np.asarray(c['log_multiplier'], float)
        obj.engine.score = np.asarray(c['score'], float)
        if any(a.shape != (5,) or not np.isfinite(a).all() for a in
               (obj.engine.log_multiplier, obj.engine.score)) or np.any(obj.engine.score <= 0):
            raise ValueError('Invalid adaptation checkpoint')
        return obj


def write_noise_csv(path, blocks, result):
    """Store the actual per-block adaptive noise diagnostics, not a replay."""
    keys = ('q_used', 'q_next', 'score')
    header = ['time_ps', 'available_ps'] + [f'{k}_{c}' for k in keys for c in COLUMNS]
    np.savetxt(path, np.column_stack((blocks['time'], blocks['available'],
               *(result[k] for k in keys))), delimiter=',', header=','.join(header), comments='')


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def segment_steps(duration, dt_fs, log_step, frame_step):
    exact = 1000*duration/dt_fs
    steps = round(exact)
    if steps <= 0 or not math.isclose(steps, exact, rel_tol=0, abs_tol=1e-7):
        raise ValueError('Lag is not an integer number of MD steps')
    if min(log_step, frame_step) <= 0 or steps % log_step or steps % frame_step:
        raise ValueError('Lag incompatible with inherited output intervals')
    if not math.isclose(AVG_PS/(dt_fs*log_step/1000), round(AVG_PS/(dt_fs*log_step/1000)), rel_tol=0, abs_tol=1e-7):
        raise ValueError('Observation interval incompatible with block averaging')
    return steps


def run_adaptive(source, output, *, seed_stage='stage_05_equil_A',
                 forcefield_names=('input.prm', 'ACN.psf'), maximum_time_ps=200.,
                 launcher='~/bin/run-SN.sh', dry_run=False, assessment_window_ps=20.,
                 calibration_mode='legacy', calibration_window_ps=20.,
                 calibration_path=None, lag_policy=LagPolicy(), boundary_hook=None):
    """Branch from a validated workflow boundary; never modify source."""
    from .kalman_analysis import load_observations
    from .continuation import prepare_continuation, _read_card, _real
    from .run_validation import check_run
    from .dynemol import run
    from .equilibration import assess_run, RollingAssessment
    from .analysis import summarize_stage
    from .thermal import read_thermal_metadata

    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source in output.parents:
        raise ValueError('Choose a new output directory outside the source workflow')
    records = json.loads((source/'workflow_history.json').read_text())
    matches = [i for i, r in enumerate(records) if r['stage'] == seed_stage]
    if len(matches) != 1:
        raise ValueError('Seed stage not uniquely identified')
    prefix = records[:matches[0]+1]
    rec = prefix[-1]
    previous = (source/rec['relative_directory']).resolve()
    if not previous.is_relative_to(source) or previous == source:
        raise ValueError('Invalid seed directory')
    checked = check_run(previous)
    if not checked.ok:
        raise RuntimeError('Seed validation: '+'; '.join(checked.errors))
    card = _read_card(previous/'card.inpt')
    dt = float(rec['dt_fs']); elapsed = float(rec['cumulative_time_ps'])
    if not math.isclose(elapsed, rec['start_time_ps']+rec['duration_ps'], abs_tol=1e-9, rel_tol=0):
        raise ValueError('Inconsistent seed time')
    if not math.isclose(dt, 1000*(_real(card['t_f'])-_real(card.get('t_i','0')))/int(card['n_t']), abs_tol=1e-9, rel_tol=0):
        raise ValueError('Seed card and history time step disagree')
    log_step, frame_step = int(card['mm_log_step']), int(card['mm_frame_step'])
    T, P = _real(card['temperature']), _real(card['pressure'])
    if (T, P) != (300., 1.):
        raise ValueError('This first experiment uses the validated 300 K / 1 atm criteria')
    meta = read_thermal_metadata(previous)
    if meta is None:
        raise ValueError('Seed thermal metadata missing')
    n_molecules = meta.active_molecules
    for name in forcefield_names:
        if Path(name).name != name or not (previous/name).is_file():
            raise ValueError(f'Missing or invalid force field file: {name}')
    policy = Policy(maximum_time_ps=maximum_time_ps, continuation_ps=lag_policy.normal_ps)
    calibration_summary = None
    if calibration_mode == 'legacy':
        cal_path = source/'kalman_diagonal/summary.json'
        calibration = read_calibration(cal_path)
        data = load_observations(source, records=prefix)
    elif calibration_mode == 'external':
        if calibration_path is None:
            raise ValueError('External calibration requires a file')
        cal_path = Path(calibration_path).expanduser().resolve(strict=True)
        calibration = read_calibration(cal_path)
        # New regime only: no old observations or filter checkpoint.
        data = load_observations(source, records=[rec], initial_time_ps=float(rec['start_time_ps']))
    elif calibration_mode == 'auto':
        # Earlier stages may have different integration/thermostat settings.
        data = load_observations(source, records=[rec], initial_time_ps=float(rec['start_time_ps']))
        calibration, calibration_summary = automatic_calibration(data, calibration_window_ps)
        cal_path = output/'automatic_calibration.json'
    else:
        raise ValueError('Unknown calibration mode')
    stream = StreamingTrend(calibration)
    b, result = stream.process(data)
    # Use the same CSV/trend interface as the retrospective tests.
    from tempfile import TemporaryDirectory
    trend_history = TrendHistory()
    with TemporaryDirectory() as tmp:
        csv = Path(tmp)/'seed.csv'
        write_csv(csv, data, b, result)
        trends = trend_history.append_csv(csv, elapsed, stage=seed_stage)
    rolling = RollingAssessment(assessment_window_ps, target_temperature=T, target_pressure=P)
    # Only the seed stage shares the fixed continuation settings by construction.
    # Earlier stages inform the Kalman filter, not conventional rolling screening.
    def assessment(path, steps, times, raw, trends, time):
        stage_a = assess_run(path, dt, steps, n_molecules, target_temperature=T, target_pressure=P)
        if (stage_a['checks'].get('numerical') is True and
                stage_a['checks'].get('thermal_description') is True and
                stage_a['status'] in ('insufficient_duration', 'continue_relaxation', 'passes_screening')):
            a = rolling.append(times, raw, stage_a)
        else:
            a = stage_a  # Never mask a stage validation failure.
        rho = raw[:,2]
        decision = decide_adaptive(a, simulation_validated=True, elapsed_ps=time,
                    density_range=(float(rho.min()),float(rho.max())), trends=trends, policy=policy, lag_policy=lag_policy)
        return a, decision, stage_a
    seed_mask = data.stage_index==len(data.stage_names)-1
    a, decision, seed_a = assessment(previous, rec['steps'], data.time_ps[seed_mask],
                                     data.values[seed_mask], trends, elapsed)
    def multiscale(a, trends, time, raw, records):
        rho = raw[:,2]
        return choose(a, elapsed_ps=time, density_range=(float(rho.min()),float(rho.max())),
                      trends=trends, policy=policy, lag_policy=lag_policy, records=[rec]+records, target=T, dt_fs=dt)
    decision, relaxation = multiscale(a, trends, elapsed, data.values[seed_mask], [])
    report = dict(seed_relaxation=relaxation, source=str(source), seed_stage=seed_stage, initial_time_ps=elapsed,
                  calibration=str(cal_path), calibration_mode=calibration_mode, dt_fs=dt, target_temperature=T, target_pressure=P,
                  thermostat_relaxation_ps=_real(card['thermal_relaxation_time']),
                  barostat_relaxation_ps=_real(card['pressure_relaxation_time']),
                  forcefield_names=list(forcefield_names), policy=asdict(policy),
                   lag_policy=asdict(lag_policy),
                  seed_decision=asdict(decision), seed_trends=trends,
                  seed_assessment=a, seed_segment_assessment=seed_a,
                  assessment_window_ps=assessment_window_ps)
    if calibration_summary is not None:
        report['automatic_calibration'] = calibration_summary
    if decision.action == 'continue':
        report['first_steps'] = segment_steps(decision.next_duration_ps, dt, log_step, frame_step)
    print(f'\nRegime: {output.parent.name} | dt = {dt:g} fs | maximum duration = {maximum_time_ps:g} ps', flush=True)
    print_decision(seed_stage, elapsed, a, decision)
    print_relaxation(relaxation)
    if dry_run:
        # Validate actual restart preparation in a disposable directory.
        if decision.action == 'continue':
            with TemporaryDirectory(prefix='dynemol-adaptive-preflight-') as tmp:
                prep = prepare_continuation(previous, Path(tmp)/'segment',
                    [previous/f for f in forcefield_names],
                    duration_ps=decision.next_duration_ps, steps=report['first_steps'],
                    system_kind='periodic')
                if not prep.ok:
                    raise RuntimeError('; '.join(prep.errors))
                print('Restart preparation: PASS (temporary directory; no MD)', flush=True)
        return report
    output.mkdir(parents=True, exist_ok=False)
    if calibration_summary is not None:
        dump(cal_path, calibration_summary)
    if calibration_mode == 'external':
        dump(output/'external_calibration.json', json.loads(cal_path.read_text()))
    dump(output/'adaptive_config.json', report)
    dump(output/'seed_checkpoint.json', stream.checkpoint())
    write_csv(output/'seed_kalman.csv', data, b, result)
    write_noise_csv(output/'seed_kalman_noise.csv', b, result)
    history = []
    save_history(output, history)
    return continue_segments(output, history, previous, elapsed, decision, stream,
                             trend_history, assessment, card, meta, dt, log_step,
                             frame_step, forcefield_names, launcher, boundary_hook=boundary_hook, multiscale=multiscale)


def continue_segments(output, history, previous, elapsed, decision, stream,
                      trend_history, assessment, card, meta, dt, log_step,
                      frame_step, forcefield_names, launcher, *, boundary_hook=None, multiscale=None):
    """Shared execution loop for fresh and explicitly resumed workflows."""
    from .kalman_analysis import load_observations
    from .continuation import prepare_continuation, _read_card, _real
    from .run_validation import check_run
    from .dynemol import run
    from .analysis import summarize_stage
    from .thermal import read_thermal_metadata

    while decision.action == 'continue':
        duration = decision.next_duration_ps
        steps = segment_steps(duration, dt, log_step, frame_step)
        name = f'stage_{len(history)+1:02d}_adaptive'
        path = output/name
        record = dict(stage=name, relative_directory=name, directory=str(path),
                      status='preparing', start_time_ps=elapsed, duration_ps=duration,
                      planned_end_time_ps=elapsed+duration, steps=steps, dt_fs=dt,
                      previous_directory=str(previous), input_decision=asdict(decision),
                      updates={}, started_at=timestamp())
        history.append(record); save_history(output, history)
        print(f'Running {name}: {duration:g} ps ({steps:,} steps)', flush=True)
        start = perf_counter()
        try:
            prep = prepare_continuation(previous, path, [previous/f for f in forcefield_names],
                        duration_ps=duration, steps=steps, system_kind='periodic')
            record['preparation_warnings'] = list(prep.warnings)
            if not prep.ok:
                raise RuntimeError('; '.join(prep.errors))
            record['effective_card'] = (path/'card.inpt').read_text()
            # No physical setting or output grid may change in this experiment.
            timing = {'t_i', 't_f', 'n_t', 'read_velocities'}
            if ({k:v for k,v in _read_card(path/'card.inpt').items() if k not in timing} !=
                    {k:v for k,v in card.items() if k not in timing}):
                raise RuntimeError('Incompatible continuation card for rolling assessment')
            for fname in forcefield_names:
                if (path/fname).read_bytes() != (previous/fname).read_bytes():
                    raise RuntimeError('Force field changed across continuation')
            update_stage(output, history, record, status='running')
            run_start = perf_counter(); run(path, launcher=launcher)
            record['md_launcher_elapsed_s'] = perf_counter()-run_start
            update_stage(output, history, record, status='validating')
            validation = check_run(path)
            record['execution_warnings'] = list(validation.warnings)
            record['execution_errors'] = list(validation.errors)
            if not validation.ok:
                raise RuntimeError('; '.join(validation.errors))
            if read_thermal_metadata(path) != meta:
                raise RuntimeError('Thermal metadata changed across the continuation')
            end = elapsed+duration
            update_stage(output, history, record, status='analyzing', simulation_validated=True,
                         cumulative_time_ps=end)
            record['analysis'] = summarize_stage(path, dt, system_kind='periodic',
                                                 blocks=summary_block_count(duration))
            # Explicit record supplied only after numerical validation. The on-disk
            # history remains analyzing until the decision and checkpoint are saved.
            current = load_observations(output, records=[dict(record,status='completed')],
                                        initial_time_ps=elapsed)
            block, filtered = stream.process(current)
            csv = path/'kalman.csv'; write_csv(csv, current, block, filtered)
            write_noise_csv(path/'kalman_noise.csv', block, filtered)
            trends = trend_history.append_csv(csv, end, stage=name)
            a, decision, stage_a = assessment(path, steps, current.time_ps, current.values, trends, end)
            if multiscale is not None:
                decision, relaxation = multiscale(a, trends, end, current.values,
                    history[:-1]+[dict(record, status='completed')])
                record['relaxation_analysis'] = relaxation
            dump(path/'kalman_checkpoint.json', stream.checkpoint())
            update_stage(output, history, record, status='completed', completed_at=timestamp(),
                         assessment=a, segment_assessment=stage_a, trends=trends, decision=asdict(decision),
                         kalman_elapsed_s=filtered['elapsed_s'],
                         non_md_elapsed_s=perf_counter()-start-record['md_launcher_elapsed_s'])
            advisory = diagnose(history) if abs(_real(card["temperature"]) - 300.) < 1e-8 else None
            if advisory is not None:
                update_stage(output, history, record, thermal_stagnation=advisory)
            if boundary_hook is not None and decision.action == 'continue':
                intervention = boundary_hook(history)
                if intervention is not None:
                    decision = replace(decision, action='physical_intervention',
                                       reason=intervention['reason'], next_duration_ps=0.)
                    update_stage(output, history, record, physical_intervention=intervention,
                                 decision=asdict(decision))
            print_decision(name, end, a, decision)
            if multiscale is not None:
                print_relaxation(relaxation)
            if advisory is not None:
                print('Diagnostic: ' + advisory['reason'] + '.', flush=True)
                print('Thermal stagnation alone does not justify changing integration parameters.', flush=True)
            elapsed, previous = end, path
        except (Exception, KeyboardInterrupt) as exc:
            update_stage(output, history, record,
                         status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         failed_phase=record['status'], error=str(exc), ended_at=timestamp())
            raise
    final = dict(final_time_ps=elapsed, decision=asdict(decision), last_directory=str(previous))
    dump(output/'final_decision.json', final)
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='simulations/test26')
    p.add_argument('--output', default='simulations/test27')
    p.add_argument('--forcefield', nargs='+', default=['input.prm','ACN.psf'])
    p.add_argument('--launcher', default='~/bin/run-SN.sh')
    p.add_argument('--maximum-time-ps', type=float, default=200.)
    p.add_argument('--assessment-window-ps', type=float, default=20.)
    p.add_argument('--seed-stage', default='stage_05_equil_A')
    p.add_argument('--calibration', choices=('legacy', 'auto'), default='legacy')
    p.add_argument('--calibration-window-ps', type=float, default=20.)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    run_adaptive(a.source, a.output, seed_stage=a.seed_stage, forcefield_names=a.forcefield,
                 maximum_time_ps=a.maximum_time_ps, launcher=a.launcher, dry_run=a.dry_run,
                 assessment_window_ps=a.assessment_window_ps,
                 calibration_mode=a.calibration, calibration_window_ps=a.calibration_window_ps)

if __name__ == '__main__':
    main()
