"""Synthetic regression and optional retrospective boundary decision audit."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from tools.controller_trends import TrendHistory, assess_csv, TARGETS
from tools.kalman_visualization import load_segments, generate_figures, LABELS


def retrospective(root):
    from tools.controller import Policy
    from tools.controller_lag import decide_adaptive
    from tools.kalman_analysis import load_observations
    root=Path(root)
    config=json.loads((root/'adaptive_config.json').read_text())
    history=json.loads((root/'workflow_history.json').read_text())
    policy=Policy(**config['policy'])
    trends=TrendHistory()
    seed=trends.append_csv(root/'seed_kalman.csv',config['initial_time_ps'],stage=config['seed_stage'])
    print('Seed:',seed['temperature_internal_K']['classification'])
    data=load_observations(root,records=history,initial_time_ps=config['initial_time_ps'])
    result=[]
    for i,r in enumerate(history):
        end=r['cumulative_time_ps']; name=r['stage']
        path=root/r['relative_directory']/'kalman.csv'
        old=assess_csv(path,name,end)
        if old!=r['trends']:
            # JSON serialization and platform floating point may differ slightly.
            for k,v in old.items():
                assert v.keys()==r['trends'][k].keys()
                for field,val in v.items():
                    original=r['trends'][k][field]
                    if isinstance(val,str): assert val==original
                    else: np.testing.assert_allclose(val,original,rtol=1e-10,atol=1e-10)
        new=trends.append_csv(path,end,stage=name)
        rho=data.values[data.stage_index==i,2]
        args=dict(simulation_validated=r['simulation_validated'],elapsed_ps=end,
                  density_range=(float(rho.min()),float(rho.max())),policy=policy)
        baseline=decide_adaptive(r['assessment'],trends=old,**args)
        recorded=r['decision']
        assert (baseline.action,baseline.next_duration_ps,tuple(baseline.failed_checks))==(recorded['action'],recorded['next_duration_ps'],tuple(recorded['failed_checks']))
        revised=decide_adaptive(r['assessment'],trends=new,**args)
        result.append(dict(stage=name,end_ps=end,old_trends=old,new_trends=new,
                           recorded_decision=recorded,revised_decision=dict(action=revised.action,reason=revised.reason,next_duration_ps=revised.next_duration_ps,failed_checks=revised.failed_checks)))
        print(f'{name} {end:.2f} ps: {old["temperature_internal_K"]["classification"]} -> {new["temperature_internal_K"]["classification"]}; {baseline.action}/{baseline.next_duration_ps:g} -> {revised.action}/{revised.next_duration_ps:g}')
    output=root/'kalman_trend_audit.json'
    with output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print('Retrospective baseline reproduction: PASS; audit:',output)
    print('Revised decisions are conditional on recorded boundaries, not a new MD trajectory.')


def synthetic(plot=False):
    with TemporaryDirectory() as tmp:
        root=Path(tmp); history=[]
        fields=['time_ps','available_ps','stage','samples','partial','nis']+[p+'_'+c for p in ('observed','estimated','rate_per_ps','level_sd','rate_sd_per_ps','whitened_innovation') for c in LABELS]
        def write(path,name,start,end):
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
                for a in np.arange(start+.5,end+.01,.5):
                    row=dict(time_ps=a-.24,available_ps=a,stage=name,samples=25,partial=0,nis=5.)
                    for c in LABELS:
                        v=330. if c=='temperature_internal_K' else TARGETS.get(c,(1.,0.))[0]
                        for k,x in zip(('observed','estimated','rate_per_ps','level_sd','rate_sd_per_ps','whitened_innovation'),(v,v,-2. if c=='temperature_internal_K' else 0.,1.,.2,1.)):
                            row[k+'_'+c]=x
                    w.writerow(row)
        write(root/'seed_kalman.csv','seed',60,80)
        t=TrendHistory(); t.append_csv(root/'seed_kalman.csv',80,stage='seed')
        for i in range(3):
            start=80+5*i; end=start+5; name=f'stage_{i+1}'
            path=root/name; path.mkdir(); write(path/'kalman.csv',name,start,end)
            history.append(dict(stage=name,relative_directory=name,status='completed',simulation_validated=True,start_time_ps=start,duration_ps=5,cumulative_time_ps=end))
            assert assess_csv(path/'kalman.csv',name,end)['temperature_internal_K']['classification']=='insufficient_history'
            r=t.append_csv(path/'kalman.csv',end,stage=name)
            assert r['temperature_internal_K']['classification']=='approaching'
            np.testing.assert_allclose(r['temperature_internal_K']['estimated_drift'],-10.)
            assert len(t.rows)==11
        try: t.append_csv(path/'kalman.csv',100,stage=name)
        except ValueError: pass
        else: raise AssertionError('Overlapping blocks accepted')
        # Future blocks are rejected without mutating the state.
        future=root/'future.csv'; write(future,'future',95,100)
        try: t.append_csv(future,97,stage='future')
        except ValueError: pass
        else: raise AssertionError('Unavailable blocks accepted')
        assert t.boundary==95
        (root/'workflow_history.json').write_text(json.dumps(history))
        (root/'adaptive_config.json').write_text(json.dumps(dict(initial_time_ps=80)))
        (root/'seed_checkpoint.json').write_text(json.dumps(dict(averaging_ps=.5,L_ps=5)))
        cols,a,n,b,avg,L=load_segments(root)
        assert len(a['time_ps'])==30 and n is None and len(b)==3 and avg==.5 and L==5
        assert a['time_ps'][0]>80 and a['available_ps'][-1]==95
        if plot:
            paths=generate_figures(root,segmented=True,dpi=60)
            assert len(paths)==7 and all(p.is_file() for p in paths)
        # Future runs save the per-block process noise and EMA scores.
        for r in history:
            path=root/r['relative_directory']
            with (path/'kalman.csv').open() as f: rows=list(csv.DictReader(f))
            header=['time_ps','available_ps']+[k+'_'+c for k in ('q_used','q_next','score') for c in LABELS]
            with (path/'kalman_noise.csv').open('w',newline='') as f:
                w=csv.writer(f); w.writerow(header)
                for row in rows: w.writerow([row['time_ps'],row['available_ps']]+[.024]*10+[1.]*5)
        _,_,n,_,_,_=load_segments(root)
        assert len(n['time_ps'])==30
        if plot:
            paths=generate_figures(root,segmented=True,dpi=60,output=root/'with_noise')
            assert len(paths)==9 and all(p.is_file() for p in paths)
            print('Nine segmented figures with saved noise diagnostics: PASS')
        print('Continuous history, bounded storage, causality, overlap rejection, segmented loader: PASS')
        if plot: print('Seven legacy segmented figures: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--test28'); p.add_argument('--plot',action='store_true'); a=p.parse_args()
    synthetic(a.plot)
    if a.test28: retrospective(a.test28)
