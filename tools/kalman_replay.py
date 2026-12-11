"""Exploratory offline Kalman replay; never launches Dynemol.

R is calibrated retrospectively on a selected stage tail. Fixed R and q
are used throughout each replay, so early nonequilibrium uncertainties are
not calibrated. Averages are timestamped at their sample mean time and
become available only at the last sample of the block.
"""
from pathlib import Path
from time import perf_counter
import csv
import json
import numpy as np
from .kalman import LocalTrendKalman
from .kalman_noise import characterize


def aggregate(data, duration_ps=0.):
    """Nonoverlapping, stage-local blocks; retain and flag short blocks."""
    if not np.isfinite(duration_ps) or duration_ps < 0:
        raise ValueError('Invalid averaging duration')
    t, z, idx = data.time_ps, data.values, data.stage_index
    times, available, values, stages, counts, partial = [], [], [], [], [], []
    for i in range(len(data.stage_names)):
        mask = idx == i
        ts, zs = t[mask], z[mask]
        if len(ts) < 2:
            raise ValueError('At least two samples per stage required')
        dt = float(np.mean(np.diff(ts)))
        if dt <= 0 or not np.allclose(np.diff(ts), dt, rtol=1e-7, atol=1e-10):
            raise ValueError('Uniform stage sampling required')
        m = 1 if duration_ps == 0 else max(1, round(duration_ps/dt))
        if duration_ps and not np.isclose(m*dt, duration_ps, rtol=1e-7, atol=1e-10):
            raise ValueError('Averaging duration must be a multiple of each stage sampling interval')
        for j in range(0,len(ts),m):
            a, b = ts[j:j+m], zs[j:j+m]
            times.append(a.mean()); available.append(a[-1]); values.append(b.mean(axis=0))
            stages.append(i); counts.append(len(a)); partial.append(len(a)!=m)
    return dict(time=np.array(times), available=np.array(available), values=np.array(values),
                stage=np.array(stages), counts=np.array(counts), partial=np.array(partial))


def calibrate(data, duration_ps, calibration_stage=-1):
    """Estimate covariance on detrended tail; block covariance uses same width."""
    i = int(calibration_stage) % len(data.stage_names)
    mask = data.stage_index == i
    result = characterize(data.time_ps[mask],data.values[mask],
                          block_durations=(duration_ps,) if duration_ps else ())
    if duration_ps:
        if not result['blocks'] or not np.isclose(result['blocks'][0]['duration_ps'],duration_ps):
            raise ValueError('Not enough calibration blocks or incompatible averaging duration')
        R = result['blocks'][0]['covariance']
        count = result['blocks'][0]['count']
    else:
        R, count = result['covariance'], result['samples']
    scale = np.sqrt(np.diag(R))
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError('Invalid calibration variance')
    C = R/np.outer(scale,scale)
    # Tiny regularization only if needed; report the actual applied amount.
    ridge = max(0., 1e-8 - float(np.linalg.eigvalsh(C)[0]))
    C = C + ridge*np.eye(len(scale))
    return dict(reference=result['mean'], scale=scale, R=C, ridge=ridge,
                samples=count, stage=data.stage_names[i])


def replay(blocks, calibration, L_ps):
    """Fixed-noise replay. First block initializes levels, not a second update."""
    start = perf_counter()
    t, z = blocks['time'], blocks['values']
    ref, scale, R = (calibration[k] for k in ('reference','scale','R'))
    n = z.shape[1]
    L = np.broadcast_to(np.asarray(L_ps,float),(n,)).copy()
    if not np.isfinite(L).all() or np.any(L <= 0):
        raise ValueError('L must be positive and finite')
    q = 3/L**3
    zn = (z-ref)/scale
    # Broad initial rate uncertainty: one observation SD per L.
    P = np.zeros((2*n,2*n)); P[:n,:n] = R; P[n:,n:] = np.diag(1/L**2)
    kf = LocalTrendKalman(t[0],zn[0],np.zeros(n),P,q,R)
    states = [kf.state]; sd = [np.sqrt(np.diag(kf.covariance))]
    innovation = [np.full(n,np.nan)]; nis = [np.nan]
    for ti,zi in zip(t[1:],zn[1:]):
        r = kf.step(ti,zi)
        states.append(kf.state)
        sd.append(np.sqrt(np.maximum(0,np.diag(r['covariance']))))
        innovation.append(np.linalg.solve(np.linalg.cholesky(r['innovation_covariance']),r['innovation']))
        nis.append(r['nis'])
    states, sd = np.asarray(states), np.asarray(sd)
    return dict(levels=states[:,:n]*scale+ref, rates=states[:,n:]*scale,
                level_sd=sd[:,:n]*scale, rate_sd=sd[:,n:]*scale,
                whitened=np.asarray(innovation), nis=np.asarray(nis),
                q_normalized=q, elapsed_s=perf_counter()-start)


def diagnostics(blocks, result, i):
    # Last half by number of blocks, omit initial update and short blocks.
    ids = np.flatnonzero(blocks['stage']==i)
    ids = ids[len(ids)//2:]
    ids = ids[(~blocks['partial'][ids]) & np.isfinite(result['nis'][ids])]
    if len(ids)<3:
        return None
    w = result['whitened'][ids]
    return dict(count=len(ids), mean_nis=float(result['nis'][ids].mean()),
                whitened_lag1=[float(np.corrcoef(v[:-1],v[1:])[0,1]) if np.std(v[:-1])>0 and np.std(v[1:])>0 else None for v in w.T],
                final_levels=result['levels'][ids[-1]].tolist(),
                final_rates=result['rates'][ids[-1]].tolist(),
                final_level_sd=result['level_sd'][ids[-1]].tolist(),
                final_rate_sd=result['rate_sd'][ids[-1]].tolist())


def write_csv(path, data, b, r):
    columns = ['time_ps','available_ps','stage','samples','partial','nis']
    for prefix in ('observed','estimated','rate_per_ps','level_sd','rate_sd_per_ps','whitened_innovation'):
        columns += [prefix+'_'+name for name in data.columns]
    with path.open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(columns)
        for i in range(len(b['time'])):
            writer.writerow([b['time'][i],b['available'][i],data.stage_names[b['stage'][i]],b['counts'][i],int(b['partial'][i]),r['nis'][i],
                *b['values'][i],*r['levels'][i],*r['rates'][i],*r['level_sd'][i],*r['rate_sd'][i],*r['whitened'][i]])


def main():
    import argparse
    from .kalman_analysis import load_observations
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir'); p.add_argument('--output',type=Path)
    p.add_argument('--averaging',type=float,nargs='+',default=[0.,.5,1.])
    p.add_argument('--L',type=float,nargs='+',default=[2.,5.,10.],help='Common L values in ps (sweep)')
    p.add_argument('--calibration-stage',type=int,default=-1,help='Zero-based index; -1 is final stage')
    p.add_argument('--allow-archived-validation',action='store_true')
    a=p.parse_args()
    data=load_observations(a.workdir,allow_archived_validation=a.allow_archived_validation)
    if not -len(data.stage_names)<=a.calibration_stage<len(data.stage_names):
        p.error('Invalid calibration stage')
    out=a.output or Path(a.workdir)/'kalman_replay'
    out.mkdir(parents=True,exist_ok=False)
    summary=dict(mode='retrospective exploratory; not prospective validation',columns=data.columns,
                 notes='Fixed stage-tail R; partial blocks use same R; autocorrelation ignored; SDs are model-based, not validated confidence intervals.',runs=[])
    for duration in a.averaging:
        b=aggregate(data,duration); c=calibrate(data,duration,a.calibration_stage)
        for L in a.L:
            r=replay(b,c,L)
            name=f'avg_{duration:g}ps_L_{L:g}ps'
            write_csv(out/(name+'.csv'),data,b,r)
            row=dict(name=name,averaging_ps=duration,L_ps=L,observations=len(b['time']),partial_blocks=int(b['partial'].sum()),
                     calibration_stage=c['stage'],calibration_samples=c['samples'],reference=c['reference'].tolist(),scale=c['scale'].tolist(),
                     normalized_R=c['R'].tolist(),ridge=c['ridge'],q_normalized=r['q_normalized'].tolist(),elapsed_s=r['elapsed_s'],
                     stage_diagnostics={name:diagnostics(b,r,i) for i,name in enumerate(data.stage_names)})
            summary['runs'].append(row)
            last=row['stage_diagnostics'][data.stage_names[-1]]
            print(f'{name}: {len(b["time"])} observations, {row["partial_blocks"]} partial, {r["elapsed_s"]:.3f} s; final-tail mean NIS={last["mean_nis"]:.3f}' if last else name)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('Saved:',out)

if __name__=='__main__':
    main()
