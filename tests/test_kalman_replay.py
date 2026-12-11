"""Synthetic tests for offline replay, independent of Dynemol files."""
from types import SimpleNamespace
import numpy as np
from tools.kalman_replay import aggregate, calibrate, replay


def main():
    rng=np.random.default_rng(22)
    t=np.r_[np.arange(1,11)*.01,.1+np.arange(1,501)*.02]
    z=np.column_stack((300+.2*t,.74+1e-5*t))+rng.normal(size=(len(t),2))*[2,1e-4]
    data=SimpleNamespace(time_ps=t,values=z,stage_index=np.r_[np.zeros(10,int),np.ones(500,int)],stage_names=('short','long'))
    b=aggregate(data,.5)
    assert len(b['time'])==21 and b['partial'].sum()==1
    assert b['counts'][0]==10 and b['counts'][1]==25
    assert np.all(b['available']>=b['time']) and np.all(np.diff(b['time'])>0)
    np.testing.assert_allclose(b['values'][0],z[:10].mean(axis=0))
    print('stage_local_averaging: PASS')
    c=calibrate(data,.5)
    np.testing.assert_allclose(np.diag(c['R']),1,atol=1e-8)
    r=replay(b,c,5)
    np.testing.assert_allclose(r['levels'][0],b['values'][0]); assert np.isnan(r['nis'][0])
    assert np.isfinite(r['levels']).all() and np.all(r['level_sd']>0)
    print('normalized_replay: PASS')
    raw=aggregate(data,0); c=calibrate(data,0)
    full=replay(raw,c,5); prefix={k:v[:200] for k,v in raw.items()}
    sub=replay(prefix,c,5)
    np.testing.assert_allclose(full['levels'][:200],sub['levels'])
    np.testing.assert_allclose(full['rates'][:200],sub['rates'])
    print('causal_updates_fixed_calibration: PASS')
    try: replay(raw,c,0)
    except ValueError: pass
    else: raise AssertionError('invalid L accepted')
    print('invalid_parameters: PASS')

if __name__=='__main__': main()
