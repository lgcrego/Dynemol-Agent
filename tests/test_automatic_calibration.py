"""Seed-local calibration regression; no Dynemol required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from tools.adaptive_workflow import automatic_calibration, read_calibration, StreamingTrend, COLUMNS
from tools.kalman_noise import characterize


def main():
    rng = np.random.default_rng(30)
    t = 81.01 + np.arange(1, 1501)*.02
    z = np.array([300., 310., .74, 1., -.56]) + rng.normal(size=(len(t),5))*[15.,9.,.0002,.4,.006]
    def data(t,z):
        return SimpleNamespace(time_ps=t, values=z, stage_index=np.zeros(len(t),int), stage_names=('pilot',), columns=COLUMNS)
    c, summary = automatic_calibration(data(t,z))
    expected = characterize(t[-1000:],z[-1000:],tail_fraction=1.,block_durations=(.5,))
    np.testing.assert_allclose(c[1]**2,np.diag(expected['blocks'][0]['covariance']))
    assert summary['blocks']==40 and summary['samples']==1000
    np.testing.assert_allclose(summary['q_physical'],3*c[1]**2/125)
    np.testing.assert_array_equal(c[2],np.eye(5))
    # No influence from observations outside the selected tail.
    zz=z.copy(); zz[:500]+=100
    np.testing.assert_array_equal(automatic_calibration(data(t,zz))[0][1],c[1])
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'summary.json';p.write_text(json.dumps(summary,allow_nan=False))
        restored=read_calibration(p)
        for a,b in zip(c[:3],restored[:3]): np.testing.assert_array_equal(a,b)
    stream=StreamingTrend(c); b,r=stream.process(data(t,z))
    assert len(b['time'])==60 and np.isfinite(r['levels']).all()
    for short in (data(t[:500],z[:500]),data(t[:-1],z[:-1]),data(t,np.ones_like(z))):
        try: automatic_calibration(short)
        except ValueError: pass
        else: raise AssertionError('Invalid seed accepted')
    print('Automatic calibration: tail selection, covariance, Q, JSON roundtrip, replay and rejection tests PASS')

if __name__=='__main__': main()
