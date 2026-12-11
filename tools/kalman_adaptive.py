"""Bounded innovation-based adaptation of process noise, with fixed R.

Experimental covariance matching heuristic, not Bayesian noise inference.
Only completed observations influence subsequent predictions. Time in ps.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from .kalman import LocalTrendKalman
from .kalman_replay import aggregate, calibrate, replay, diagnostics, write_csv


@dataclass(frozen=True)
class Adaptation:
    memory_ps: float = 0.5
    response_ps: float = 1.0
    minimum: float = 0.01
    maximum: float = 1e8
    deadband: float = 0.25
    log_rate_limit: float = 8.0
    score_cap: float = 100.0

    def __post_init__(self):
        v = list(asdict(self).values())
        if (not np.isfinite(v).all() or min(v) <= 0 or
            not self.minimum <= 1 <= self.maximum or self.deadband >= 1 or
            self.score_cap <= 1):
            raise ValueError('Invalid adaptation settings')


class AdaptiveTrend:
    """Wrap the unchanged generic engine via its public constructor/state.

    Reconstructing the engine at each step preserves state and covariance,
    while permitting a new q without accessing private attributes.
    """
    def __init__(self, time, levels, rates, covariance, q, R, settings=Adaptation()):
        self.base_q = np.asarray(q, float).copy()
        if np.any(self.base_q <= 0):
            raise ValueError('Adaptive reference q must be positive')
        self.R = np.asarray(R, float).copy()
        self.settings = settings
        self.filter = LocalTrendKalman(time, levels, rates, covariance, q, R)
        self.log_multiplier = np.zeros(self.filter.n)
        self.score = np.ones(self.filter.n)

    @property
    def q(self):
        return self.base_q * np.exp(self.log_multiplier)

    def step(self, time, observation):
        dt = float(time) - self.filter.time
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Time must strictly increase')
        n = self.filter.n
        x = self.filter.state
        used = self.q
        engine = LocalTrendKalman(self.filter.time, x[:n], x[n:],
                                  self.filter.covariance, used, self.R)
        result = engine.step(time, observation)
        # Marginal standardized squared innovations retain observable identity;
        # Cholesky-whitened components mix variables and depend on ordering.
        s = self.settings
        ratio = result['innovation']**2 / np.diag(result['innovation_covariance'])
        weight = -np.expm1(-dt/s.memory_ps)
        score = (1-weight)*self.score + weight*np.minimum(ratio, s.score_cap)
        # Deadband suppresses small fluctuations; log-space bounded adjustment.
        error = np.log(np.maximum(score, 1e-12))
        error = np.sign(error)*np.maximum(np.abs(error)-s.deadband, 0.)
        change = dt*np.clip(error/s.response_ps, -s.log_rate_limit, s.log_rate_limit)
        self.log_multiplier = np.clip(self.log_multiplier+change,
                                      np.log(s.minimum), np.log(s.maximum))
        self.score = score
        self.filter = engine
        result.update(q_used=used, q_next=self.q.copy(), score=score.copy())
        return result


def adaptive_replay(blocks, calibration, L_ps=5., settings=Adaptation()):
    start = perf_counter()
    t, z = blocks['time'], blocks['values']
    ref, scale, R = (calibration[k] for k in ('reference','scale','R'))
    n = z.shape[1]
    L = np.broadcast_to(np.asarray(L_ps,float),(n,)).copy()
    if not np.isfinite(L).all() or np.any(L<=0):
        raise ValueError('Invalid L')
    q = 3/L**3
    zn = (z-ref)/scale
    P = np.zeros((2*n,2*n)); P[:n,:n] = R; P[n:,n:] = np.diag(1/L**2)
    kf = AdaptiveTrend(t[0],zn[0],np.zeros(n),P,q,R,settings)
    states=[kf.filter.state]; sd=[np.sqrt(np.diag(P))]
    whitened=[np.full(n,np.nan)]; nis=[np.nan]
    used=[q.copy()]; following=[q.copy()]; scores=[kf.score.copy()]
    for ti,zi in zip(t[1:],zn[1:]):
        r=kf.step(ti,zi)
        states.append(kf.filter.state); sd.append(np.sqrt(np.maximum(0,np.diag(r['covariance']))))
        whitened.append(np.linalg.solve(np.linalg.cholesky(r['innovation_covariance']),r['innovation']))
        nis.append(r['nis']); used.append(r['q_used']); following.append(r['q_next']); scores.append(r['score'])
    states,sd=np.asarray(states),np.asarray(sd)
    return dict(levels=states[:,:n]*scale+ref,rates=states[:,n:]*scale,
                level_sd=sd[:,:n]*scale,rate_sd=sd[:,n:]*scale,
                whitened=np.asarray(whitened),nis=np.asarray(nis),q_normalized=q,
                q_used=np.asarray(used),q_next=np.asarray(following),score=np.asarray(scores),
                elapsed_s=perf_counter()-start)


def compare(data, out, averaging=(0.,.5,1.), L=5., settings=Adaptation(), *, diagonal_R=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    summary=dict(mode='retrospective exploratory; fixed tail-calibrated R',
                 settings=asdict(settings),columns=data.columns,runs=[],
                 observation_covariance="diagonal" if diagonal_R else "full")
    for duration in averaging:
        b=aggregate(data,duration); c=calibrate(data,duration)
        if diagonal_R:
            c["R"] = np.diag(np.diag(c["R"]))
        for mode, r in [('fixed',replay(b,c,L)),('adaptive',adaptive_replay(b,c,L,settings))]:
            name=f'{mode}_avg_{duration:g}ps_L_{L:g}ps'
            write_csv(out/(name+'.csv'),data,b,r)
            row=dict(name=name,elapsed_s=r['elapsed_s'],reference=c['reference'].tolist(),
                     scale=c['scale'].tolist(),normalized_R=c['R'].tolist(),
                     stage_diagnostics={s:diagnostics(b,r,i) for i,s in enumerate(data.stage_names)})
            if mode=='adaptive':
                # q_used applies to current prediction; q_next to next prediction.
                header=['time_ps','available_ps']+[f'{prefix}_{col}' for prefix in ('q_used','q_next','score') for col in data.columns]
                np.savetxt(out/(name+'_noise.csv'),np.column_stack((b['time'],b['available'],r['q_used'],r['q_next'],r['score'])),delimiter=',',header=','.join(header),comments='')
                row['stage_noise']={s:dict(final_multiplier=(r['q_next'][b['stage']==i][-1]/r['q_normalized']).tolist(),maximum_multiplier=(r['q_next'][b['stage']==i].max(axis=0)/r['q_normalized']).tolist()) for i,s in enumerate(data.stage_names)}
            summary['runs'].append(row)
            last=row['stage_diagnostics'][data.stage_names[-1]]
            print(f'{name}: {r["elapsed_s"]:.3f} s; final-tail NIS={last["mean_nis"]:.3f}' if last else name)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


def main():
    import argparse
    from .kalman_analysis import load_observations
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir'); p.add_argument('--output',type=Path)
    p.add_argument('--averaging',nargs='+',type=float,default=[0.,.5,1.])
    p.add_argument('--L',type=float,default=5.)
    p.add_argument('--memory-ps',type=float,default=.5)
    p.add_argument('--response-ps',type=float,default=1.)
    p.add_argument('--diagonal-R', action='store_true', help='Discard off-diagonal observation covariance entries')
    p.add_argument('--allow-archived-validation',action='store_true')
    a=p.parse_args()
    data=load_observations(a.workdir,allow_archived_validation=a.allow_archived_validation)
    compare(data,a.output or Path(a.workdir)/'kalman_adaptive',a.averaging,a.L,
            Adaptation(memory_ps=a.memory_ps,response_ps=a.response_ps), diagonal_R=a.diagonal_R)

if __name__=='__main__': main()
