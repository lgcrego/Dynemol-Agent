"""Offline Test 29 noise sensitivity experiment; never launches MD.
All replays share the original seed state and original physical normalization.
New R is fitted retrospectively; recorded stage boundaries are not changed.
"""
import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .kalman_analysis import load_observations
from .kalman_noise import characterize
from .kalman_replay import write_csv
from .adaptive_workflow import read_calibration, StreamingTrend, AVG_PS, L_PS
from .controller_trends import TrendHistory
from .controller import Policy
from .controller_lag import decide_adaptive


def run(root, output):
    root = Path(root).resolve()
    config = json.loads((root/'adaptive_config.json').read_text())
    records = json.loads((root/'workflow_history.json').read_text())
    source = Path(config['source'])
    seed_history = json.loads((source/'workflow_history.json').read_text())
    matches = [i for i,r in enumerate(seed_history) if r['stage']==config['seed_stage']]
    if len(matches)!=1:
        raise ValueError('Seed stage not unique')
    prefix = seed_history[:matches[0]+1]
    start = float(config['initial_time_ps'])
    data = load_observations(root, initial_time_ps=start)
    end = float(records[-1]['cumulative_time_ps'])
    mask = (data.time_ps > end-20+1e-9) & (data.time_ps <= end+1e-9)
    t,z = data.time_ps[mask],data.values[mask]
    if len(t)!=1000 or not np.allclose(np.diff(t),.02,rtol=0,atol=1e-8):
        raise ValueError('Expected 1000 uniformly spaced samples over final 20 ps')
    fit = characterize(t,z,tail_fraction=1.,block_durations=(AVG_PS,))
    block = fit['blocks'][0]
    if block['count']!=40 or not np.isclose(block['duration_ps'],AVG_PS):
        raise ValueError('Expected 40 complete calibration blocks')
    ref,scale,R,settings = read_calibration(config['calibration'])
    old_var = np.diag(R)*scale**2
    new_var = np.diag(block['covariance'])
    if not np.isfinite(new_var).all() or np.any(new_var<=0):
        raise ValueError('Invalid new observation variance')
    new_R = np.diag(new_var/scale**2)
    base = np.full(len(scale),3/L_PS**3)
    new_q = base*new_var/old_var
    seed = StreamingTrend((ref,scale,R,settings))
    seed_data = load_observations(source,records=prefix)
    sb,sr = seed.process(seed_data)
    out = Path(output); out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'seed.csv',seed_data,sb,sr)
    history = TrendHistory()
    history.append_csv(out/'seed.csv',start,stage=config['seed_stage'])
    policy = Policy(**config['policy'])
    summary = dict(notes='Retrospective fixed-trajectory sensitivity, not independent validation. Shared original seed state/covariance, adaptation scores and multipliers; R and reference q change only at Test 29 start.', columns=list(data.columns), calibration_interval_ps=[end-20,end], calibration_blocks=40, old_sd=np.sqrt(old_var).tolist(), new_sd=np.sqrt(new_var).tolist(), variance_ratio=(new_var/old_var).tolist(), calibration_block_lag1=block['lag1_correlation'].tolist(), calibration_residual_correlation=fit['correlation'].tolist(), runs={})
    for name, obs_R, q in [('original',R,base),('new_R',new_R,base),('new_R_Q',new_R,new_q)]:
        stream = copy.deepcopy(seed)
        trends_history = copy.deepcopy(history)
        stream.R = obs_R.copy(); stream.base_q = q.copy()
        stream.engine.R = obs_R.copy(); stream.engine.base_q = q.copy()
        dest = out/name; dest.mkdir()
        stages=[]; whites=[]; nises=[]; multipliers=[]; scores=[]; times=[]
        for record in records:
            current = load_observations(root,records=[record],initial_time_ps=record['start_time_ps'])
            b,r = stream.process(current)
            boundary = float(record['cumulative_time_ps'])
            path = dest/(record['stage']+'.csv')
            write_csv(path,current,b,r)
            trends = trends_history.append_csv(path,boundary,stage=record['stage'])
            rho=current.values[:,2]
            decision=asdict(decide_adaptive(record['assessment'],simulation_validated=True,elapsed_ps=boundary,density_range=(float(rho.min()),float(rho.max())),trends=trends,policy=policy))
            actual=record['decision']
            match=all(decision[k]==actual[k] for k in ('action','next_duration_ps'))
            stages.append(dict(stage=record['stage'],end_ps=boundary,trends=trends,decision=decision,recorded_decision=actual,decision_matches=match))
            keep=(~b['partial']) & np.isfinite(r['nis'])
            whites.append(r['whitened'][keep]); nises.append(r['nis'][keep]); times.append(b['time'][keep]); multipliers.append(r['q_next'][keep]/q); scores.append(r['score'][keep])
            np.savetxt(dest/(record['stage']+'_noise.csv'),np.column_stack((b['time'],b['available'],r['q_used'],r['q_next'],r['score'])),delimiter=',',header='time_ps,available_ps,'+','.join(f'{p}_{c}' for p in ('q_used','q_next','score') for c in data.columns),comments='')
        w=np.concatenate(whites); nis=np.concatenate(nises); a=np.concatenate(multipliers); score=np.concatenate(scores); time=np.concatenate(times)
        def stats(mask):
            v=w[mask]; m=a[mask]
            return dict(blocks=int(mask.sum()),mean_nis=float(nis[mask].mean()),mean_squared_whitened=np.mean(v*v,axis=0).tolist(),whitened_mean=v.mean(axis=0).tolist(),whitened_lag1=[float(np.corrcoef(x[:-1],x[1:])[0,1]) if np.std(x[:-1])>0 and np.std(x[1:])>0 else None for x in v.T],fraction_at_q_floor=np.mean(np.isclose(m,settings.minimum,rtol=1e-6,atol=0),axis=0).tolist(),mean_innovation_score=score[mask].mean(axis=0).tolist())
        summary['runs'][name]=dict(R_normalized=obs_R.tolist(),q_physical=(q*scale**2).tolist(),stages=stages,all_blocks=stats(np.ones(len(time),bool)),calibration_tail=stats(time>end-20),earlier_blocks=stats(time<=end-20))
        print(name, 'mean NIS:', round(nis.mean(),3), 'decisions matching:',sum(s['decision_matches'] for s in stages),'/',len(stages))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if not all(s['decision_matches'] for s in summary['runs']['original']['stages']):
        print('WARNING: original replay does not reproduce all recorded decisions; investigate before interpreting alternatives.')
    print('Saved:',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    run(args.workdir,args.output or args.workdir/'kalman_recalibration')
