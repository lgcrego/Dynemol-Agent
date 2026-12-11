"""Synthetic regression tests; run python3 -m tests.test_temperature_dynamics."""
import numpy as np
from tools.temperature_dynamics import correlations, running_mean, uniform_interval, first_crossing


def main():
    rng=np.random.default_rng(12); t=np.arange(5000)*.02
    x=rng.normal(size=len(t)); delay=8; y=np.r_[rng.normal(size=delay),x[:-delay]]
    lag, acf, signed, cross=correlations(t,np.column_stack((x,y)),2.)
    assert np.allclose(acf[0],1)
    assert np.isclose(signed[np.argmax(cross)],delay*.02)
    assert cross.max()>.98
    print('Correlation normalization and positive lag convention: PASS')
    tt, avg=running_mean(np.arange(20)*.5,np.arange(20.),2.)
    assert np.allclose(avg,np.arange(17)+1.5) and tt[0]==1.5
    assert len(running_mean(np.arange(20)*.5,np.arange(20.),50.)[0])==0
    print('Trailing complete windows: PASS')
    try: uniform_interval([0,.02,.06]); raise AssertionError('gap accepted')
    except ValueError: pass
    print('Sampling gap rejection: PASS')
    assert first_crossing([0,1,2],[1,.5,-.5],0)==1.5
    assert first_crossing([0,1],[1,.5],0) is None
    print('Correlation crossing diagnostics: PASS')

if __name__=='__main__': main()
