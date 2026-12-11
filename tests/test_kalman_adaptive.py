"""Synthetic regression tests for adaptive process noise."""
import numpy as np
from tools.kalman_adaptive import AdaptiveTrend, Adaptation, adaptive_replay
from tools.kalman_replay import replay


def main():
    rng=np.random.default_rng(42)
    t=np.arange(0,60,.05)
    truth=np.column_stack((np.where(t<10,0.,np.where(t<20,2*(t-10)**2,200.)),np.zeros_like(t)))
    z=truth+rng.normal(size=truth.shape)
    b=dict(time=t,values=z)
    c=dict(reference=np.zeros(2),scale=np.ones(2),R=np.eye(2))
    a=adaptive_replay(b,c); f=replay(b,c,5.)
    mask=(t>=10)&(t<20)
    rmse=lambda r: np.sqrt(np.mean((r['levels'][mask,0]-truth[mask,0])**2))
    assert rmse(a)<rmse(f)
    assert a['q_next'][mask,0].max()>10*a['q_normalized'][0]
    assert a['q_next'][mask,0].max()>10*a['q_next'][mask,1].max()
    assert a['q_next'][-1,0]<a['q_next'][mask,0].max()
    print(f'regime_change_and_individual_adaptation: PASS (RMSE {rmse(f):.3f} -> {rmse(a):.3f})')
    assert np.allclose(a['q_used'][1:],a['q_next'][:-1])
    short=adaptive_replay(dict(time=t[:400],values=z[:400]),c)
    for key in ('levels','rates','q_next','score','level_sd'):
        np.testing.assert_allclose(short[key],a[key][:400],rtol=0,atol=0)
    print('causal_prefix_and_noise_update: PASS')
    s=Adaptation(minimum=.5,maximum=2.)
    k=AdaptiveTrend(0,[0,0],[0,0],np.eye(4),[.1,.1],np.eye(2),s)
    for i in range(1,200):
        r=k.step(i*.1,[(-1.)**i*100,0])
        assert np.linalg.eigvalsh(r['covariance']).min()>-1e-10
        assert np.all(k.q>=.05-1e-12) and np.all(k.q<=.2+1e-12)
    assert np.isclose(k.q[0],.2) and np.isclose(k.q[1],.05)
    print('bounds_and_covariance: PASS')
    for kwargs in ({'memory_ps':0},{'maximum':.1},{'minimum':2}):
        try: Adaptation(**kwargs)
        except ValueError: pass
        else: raise AssertionError('Invalid configuration accepted')
    try: k.step(k.filter.time,[0,0])
    except ValueError: pass
    else: raise AssertionError('Repeated timestamp accepted')
    print('invalid_inputs: PASS')
    print('All adaptive Kalman tests passed.')

if __name__=='__main__': main()
