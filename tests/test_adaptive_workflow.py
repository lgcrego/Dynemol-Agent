"""Pure integration regressions: no Dynemol or external data needed."""
import json
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from tools.adaptive_workflow import (StreamingTrend, segment_steps, read_calibration,
                                      COLUMNS, AVG_PS, L_PS)
from tools.kalman_adaptive import adaptive_replay, Adaptation
from tools.kalman_replay import aggregate
from tools.controller_lag import recommend_lag


def main():
    rng = np.random.default_rng(71)
    t = np.arange(1, 1001)*.02
    reference = np.array([300.,300.,.74,1.,-.56])
    scale = np.array([5.,10.,.0001,.2,.007])
    z = reference+scale*(rng.normal(size=(len(t),5)) + np.exp(-t[:,None]/3)*np.arange(1,6))
    stages = np.repeat([0,1],500)
    def data(t,z,idx,names):
        return SimpleNamespace(time_ps=t,values=z,stage_index=idx,stage_names=names,columns=COLUMNS)
    full = data(t,z,stages,('a','b'))
    cal = (reference,scale,np.eye(5),Adaptation())
    direct = StreamingTrend(cal)
    b, r = direct.process(full)
    baseline = adaptive_replay(aggregate(full,AVG_PS),dict(reference=reference,scale=scale,R=np.eye(5)),L_PS)
    for key in ('levels','rates','level_sd','rate_sd','whitened','nis'):
        np.testing.assert_allclose(r[key],baseline[key],rtol=1e-12,atol=1e-12,equal_nan=True)
    print('existing adaptive replay equivalence: PASS')
    split = StreamingTrend(cal)
    _, ra = split.process(data(t[:500],z[:500],np.zeros(500,int),('a',)))
    saved = json.loads(json.dumps(split.checkpoint(),allow_nan=False))
    restored = StreamingTrend.from_checkpoint(saved)
    _, rb = restored.process(data(t[500:],z[500:],np.zeros(500,int),('b',)))
    for key in ('levels','rates','level_sd','rate_sd','whitened','nis'):
        np.testing.assert_allclose(np.concatenate((ra[key],rb[key])),r[key],rtol=1e-12,atol=1e-12,equal_nan=True)
    for key in ('state','covariance','log_multiplier','score'):
        np.testing.assert_allclose(restored.checkpoint()[key],direct.checkpoint()[key],rtol=1e-12,atol=1e-12)
    print('segmented replay and JSON checkpoint restoration: PASS')
    assert [segment_steps(v,.2,100,1000) for v in (5,10,20)] == [25000,50000,100000]
    try: segment_steps(5.001,.2,100,1000)
    except ValueError: pass
    else: raise AssertionError('Invalid output grid accepted')
    print('inherited integration and output grids: PASS')
    from dataclasses import asdict
    summary=dict(columns=COLUMNS,observation_covariance='diagonal',settings=asdict(cal[3]),runs=[dict(name='adaptive_avg_0.5ps_L_5ps',reference=reference.tolist(),scale=scale.tolist(),normalized_R=np.eye(5).tolist())])
    with TemporaryDirectory() as temp:
        p=Path(temp)/'summary.json';p.write_text(json.dumps(summary)); c=read_calibration(p)
        np.testing.assert_array_equal(c[1],scale)
        summary['observation_covariance']='full';p.write_text(json.dumps(summary))
        try: read_calibration(p)
        except ValueError: pass
        else: raise AssertionError('Full covariance accepted')
    print('fixed calibration validation: PASS')
    lag,reason=recommend_lag('continue_relaxation',['density','potential_energy'],{})
    assert lag==10 and reason.count('no_target_defined')==2
    print('untargeted observable reporting: PASS')
    print('All adaptive workflow component tests passed.')

if __name__=='__main__': main()
