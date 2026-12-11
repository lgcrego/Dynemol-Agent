"""Extend a completed budget-limited pilot/adaptive workflow in place.

No recovery from failed or interrupted invocations; no change to physical
parameters, calibration, saved lag durations or screening settings. The current
controller policy is used for future decisions. Dry run is read-only.
"""
import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from .adaptive_workflow import (StreamingTrend, continue_segments, dump,
                                segment_steps)
from .workflow_reporting import print_decision, print_final
from .controller import Policy
from .multiscale_controller import choose as choose_multiscale, print_relaxation
from .controller_lag import LagPolicy, decide_adaptive
from .controller_trends import TrendHistory
from .continuation import _read_card, _real, prepare_continuation
from .equilibration import RollingAssessment, assess_run
from .kalman_analysis import load_observations
from .run_validation import check_run
from .thermal import read_thermal_metadata
from .workflow_history import timestamp


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b):
    """Compare JSON-like diagnostics with tolerance for floating point roundoff."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple,list)) and isinstance(b, (tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a)==type(b) and a==b
    if isinstance(a, (int,float)) and isinstance(b, (int,float)):
        return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)
    return a==b


def resume(root, additional_ps=20., *, dry_run=False):
    root = Path(root).expanduser().resolve(strict=True)
    require(math.isfinite(additional_ps) and additional_ps>0, 'Invalid extension duration')
    out = root/'adaptive'; pilot = root/'pilot'
    config = read(out/'adaptive_config.json'); pc = read(root/'pilot_config.json')
    old = read(root/'final_decision.json'); old_adaptive = read(out/'final_decision.json')
    history = read(out/'workflow_history.json'); seed = read(pilot/'workflow_history.json')
    require(len(seed)==1 and bool(history), 'Expected one pilot and completed adaptive segments')
    require(old['decision']['action']=='stop_budget' and
            all(same(old[k],old_adaptive[k]) for k in old_adaptive), 'Not a consistent budget stop')
    require(same(history[-1]['decision'],old['decision']), 'History and final decision differ')
    elapsed = float(old['final_time_ps']); maximum = elapsed+additional_ps
    require(math.isfinite(maximum) and maximum>old['maximum_time_ps'], 'New budget must exceed old budget')
    require(not (root/'failure.json').exists(), 'Failed workflow is not resumable')
    require(not (root/'resume_in_progress.json').exists(), 'Previous resume incomplete or active')
    require(Path(config['source']).resolve()==pilot and seed[0]['stage']==config['seed_stage'], 'Seed mismatch')
    names = tuple(config['forcefield_names']); dt=float(config['dt_fs'])
    require(bool(names) and all(Path(n).name==n for n in names), 'Invalid force field names')
    T,P=config['target_temperature'],config['target_pressure']
    lag=LagPolicy(**config['lag_policy']); policy=replace(Policy(**config['policy']), maximum_time_ps=maximum)
    rolling=RollingAssessment(config['assessment_window_ps'],target_temperature=T,target_pressure=P)
    trend_history=TrendHistory(); cursor=0.; card=None; meta=None; previous=None
    for i,(base,rec) in enumerate([(pilot,seed[0])]+[(out,r) for r in history]):
        path=(base/rec['relative_directory']).resolve()
        require(path.parent==base and path.name==rec['stage'], 'Invalid stage directory')
        require(rec['status']=='completed' and rec['simulation_validated'] is True, 'Unvalidated stage')
        require(same(rec['start_time_ps'],cursor) and same(rec['dt_fs'],dt), 'Discontinuous stage history')
        end=cursor+rec['duration_ps']
        require(same(end,rec['cumulative_time_ps']), 'Invalid stage end')
        if previous is not None:
            require(Path(rec['previous_directory']).resolve()==previous, 'Broken restart chain')
        v=check_run(path); require(v.ok, 'Run validation: '+'; '.join(v.errors))
        c=_read_card(path/'card.inpt'); m=read_thermal_metadata(path)
        require(m is not None and int(c['n_t'])==rec['steps'] and
                same(1000*(_real(c['t_f'])-_real(c.get('t_i','0')))/int(c['n_t']),dt), 'Card timing or metadata mismatch')
        if i==0:
            card=c; meta=m; first=path
            require(same(_real(c['temperature']),T) and same(_real(c['pressure']),P) and
                    same(_real(c['thermal_relaxation_time']),config['thermostat_relaxation_ps']) and
                    same(_real(c['pressure_relaxation_time']),config['barostat_relaxation_ps']), 'Physical settings mismatch')
        else:
            timing={'t_i','t_f','n_t','read_velocities'}
            require({k:v for k,v in c.items() if k not in timing}=={k:v for k,v in card.items() if k not in timing} and m==meta, 'Physical regime changed')
        for n in names:
            require((path/n).read_bytes()==(first/n).read_bytes(), 'Force field changed')
        data=load_observations(base,records=[rec],initial_time_ps=cursor)
        stage_a=assess_run(path,dt,rec['steps'],meta.active_molecules,target_temperature=T,target_pressure=P)
        a=rolling.append(data.time_ps,data.values,stage_a)
        csv=out/'seed_kalman.csv' if i==0 else path/'kalman.csv'
        trends=trend_history.append_csv(csv,end,stage=rec['stage'])
        if i:
            require(same(a,rec['assessment']) and same(trends,rec['trends']), 'Reconstructed assessment or trends differ from saved history')
        elif 'seed_assessment' in config:
            require(same(a,config['seed_assessment']) and same(trends,config['seed_trends']), 'Reconstructed seed diagnostics differ from saved history')
        cursor=end; previous=path
    require(same(cursor,elapsed) and Path(old['last_directory']).resolve()==previous, 'Final boundary mismatch')
    stream=StreamingTrend.from_checkpoint(read(previous/'kalman_checkpoint.json'))
    require(same(stream.engine.filter.time,float(trend_history.rows[-1]['time_ps'])), 'Checkpoint timestamp mismatch')
    seed_checkpoint=read(out/'seed_checkpoint.json'); checkpoint=stream.checkpoint()
    for key in ('reference','scale','R','settings','base_q','averaging_ps','L_ps'):
        require(same(checkpoint[key],seed_checkpoint[key]), 'Checkpoint calibration changed: '+key)
    rho=data.values[:,2]
    def choose(a,trends,time,rho):
        return decide_adaptive(a,simulation_validated=True,elapsed_ps=time,
            density_range=(float(rho.min()),float(rho.max())),trends=trends,policy=policy,lag_policy=lag)
    def multiscale(a, trends, time, raw, records):
        return choose_multiscale(a, elapsed_ps=time, density_range=(float(raw[:,2].min()),float(raw[:,2].max())),
            trends=trends, policy=policy, lag_policy=lag, records=seed+records, target=T, dt_fs=dt)
    decision, relaxation=multiscale(a,trends,elapsed,data.values,history)
    require(decision.action=='continue', 'Extended budget does not permit continuation')
    log_step=int(card['mm_log_step']); frame_step=int(card['mm_frame_step'])
    steps=segment_steps(decision.next_duration_ps,dt,log_step,frame_step)
    report=dict(relaxation_analysis=relaxation,resume_from=str(previous),initial_time_ps=elapsed,maximum_time_ps=maximum,
                additional_ps=additional_ps,dt_fs=dt,restored_checkpoint_ps=checkpoint['time_ps'],
                restored_window=a['window'],decision=asdict(decision),first_steps=steps)
    with TemporaryDirectory(prefix='dynemol-resume-') as tmp:
        prep=prepare_continuation(previous,Path(tmp)/'segment',[previous/n for n in names],
                                  duration_ps=decision.next_duration_ps,steps=steps,system_kind='periodic')
        require(prep.ok,'Restart preparation: '+'; '.join(prep.errors))
    print(f'\nResume: {previous} | additional budget: {additional_ps:g} ps', flush=True)
    print_decision('restart boundary', elapsed, a, decision)
    print_relaxation(relaxation)
    if dry_run:
        return report
    # Exclusive marker prevents two resume invocations from appending concurrently.
    marker=root/'resume_in_progress.json'
    with marker.open('x') as f:
        json.dump(dict(report,started_at=timestamp()),f,indent=2)
    require(same(read(root/'final_decision.json'),old) and same(read(out/'workflow_history.json'),history), 'Workflow changed during preflight')
    archive=root/f'resume_from_{elapsed:g}ps.json'
    with archive.open('x') as f:
        json.dump(dict(report,previous_final=old,previous_adaptive_final=old_adaptive),f,indent=2)
    def assessment(path,steps,times,raw,trends,time):
        stage_a=assess_run(path,dt,steps,meta.active_molecules,target_temperature=T,target_pressure=P)
        a=rolling.append(times,raw,stage_a) if (stage_a['checks'].get('numerical') is True and stage_a['checks'].get('thermal_description') is True and stage_a['status'] in ('insufficient_duration','continue_relaxation','passes_screening')) else stage_a
        return a,choose(a,trends,time,raw[:,2]),stage_a
    final=continue_segments(out,history,previous,elapsed,decision,stream,trend_history,
                            assessment,card,meta,dt,log_step,frame_step,names,pc['launcher'],multiscale=multiscale)
    result=dict(final,pilot_ps=old['pilot_ps'],continuation_ps=final['final_time_ps']-old['pilot_ps'],maximum_time_ps=maximum)
    dump(root/'final_decision.json',result)
    marker.unlink()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workflow',required=True)
    budget=p.add_mutually_exclusive_group()
    budget.add_argument('--additional-ps',type=float)
    budget.add_argument('--additional-steps',type=int,help='Extra MD step budget in the current physical regime')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    additional_ps=20. if a.additional_ps is None else a.additional_ps
    if a.additional_steps is not None:
        if a.additional_steps <= 0:
            p.error('--additional-steps must be positive')
        cfg=read(Path(a.workflow).expanduser().resolve(strict=True)/'adaptive/adaptive_config.json')
        dt=float(cfg['dt_fs'])
        if not math.isfinite(dt) or dt <= 0:
            p.error('Invalid saved time step')
        additional_ps=a.additional_steps*dt/1000.
        print(f'Additional MD budget: {a.additional_steps:,} steps ({additional_ps:g} ps at {dt:g} fs)',flush=True)
    result=resume(a.workflow,additional_ps,dry_run=a.dry_run)
    if not a.dry_run: print_final(result)


if __name__=='__main__':
    main()
