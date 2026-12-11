"""Rolling screening regressions; optional retrospective Test 27 replay."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.equilibration import RollingAssessment


def synthetic():
    meta = dict(thermostat_algorithm='Berendsen', thermostat_type='molecular',
                temperature_dof=300, atomic_dof=1800, active_atoms=600,
                active_molecules=100)
    stage = dict(status='insufficient_duration', checks=dict(numerical=True,
                 thermal_description=True, adequate_duration=False),
                 thermal=dict(status='available', metadata=meta, total_atoms=600), warnings=[])
    t = 81.01 + np.arange(1, 1501)*.02
    z = np.tile([300., 300., .74, 1., -.56], (len(t), 1))
    rolling = RollingAssessment(20.)
    for i in range(0,1000,250):
        a = rolling.append(t[i:i+250],z[i:i+250],stage)
        assert a['status'] == ('passes_screening' if i==750 else 'insufficient_duration')
    assert a['window']['samples']==1000
    assert abs(a['statistics']['temperature_internal_K']['block_ps']-4)<1e-9
    print('four 5 ps segments form a valid 20 ps window: PASS')
    direct = RollingAssessment(20.).append(t[:1000],z[:1000],stage)
    assert a == direct
    print('segmented and continuous assessment equivalence: PASS')
    z[1000:,1]=330.
    a=rolling.append(t[1000:],z[1000:],stage)
    assert a['status']=='continue_relaxation' and not a['checks']['internal_temperature']
    assert a['window']['samples']==1000
    assert abs(a['statistics']['temperature_internal_K']['mean']-315)<1e-9
    print('old observations discarded; hot internal subsystem fails: PASS')
    bad=dict(stage, checks=dict(numerical=False,thermal_description=True))
    for tt, zz, aa in [(t[-250:]+5,z[-250:],bad),
                        (t[-250:]+10,z[-250:],stage),
                        (t[-250:],z[-250:],stage),
                        (t[-250:]+5,z[-250:],dict(stage, thermal=dict(stage['thermal'], metadata=dict(meta,active_atoms=601))))]:
        before=rolling.time.copy()
        try: rolling.append(tt,zz,aa)
        except ValueError: pass
        else: raise AssertionError('Invalid segment accepted')
        np.testing.assert_array_equal(before,rolling.time)
    print('failed validation, gaps, overlap and incompatible metadata rejected: PASS')


def retrospective(root):
    from tools.kalman_analysis import load_observations
    root=Path(root)
    records=json.loads((root/'workflow_history.json').read_text())
    assert len(records)==12 and all(r['status']=='completed' and r['simulation_validated'] is True for r in records)
    # Test 27 used the same fixed card and output grid in all segments.
    def signature(r):
        return tuple(sorted(''.join(line.split('!',1)[0].split()).lower()
                      for line in r['effective_card'].splitlines() if '=' in line.split('!',1)[0]
                      and line.split('=',1)[0].strip().lower() not in ('t_i','t_f','n_t')))
    assert len({signature(r) for r in records})==1
    data=load_observations(root,records=records,initial_time_ps=records[0]['start_time_ps'],
                           allow_archived_validation=True)
    windows={w:RollingAssessment(w) for w in (10,20,30)}
    passes={w:[] for w in windows}
    print('end_ps window_ps status internal_mean_K drift_K 2SE_K')
    for i,r in enumerate(records):
        mask=data.stage_index==i
        for w,rolling in windows.items():
            a=rolling.append(data.time_ps[mask],data.values[mask],r['assessment'])
            s=a['statistics'].get('temperature_internal_K')
            end=r['cumulative_time_ps']
            print(f'{end:.2f} {w} {a["status"]}', '' if s is None else
                  f'{s["mean"]:.4f} {s["drift"]:.4f} {2*s["block_se"]:.4f}')
            if a['status']=='passes_screening': passes[w].append(round(end,2))
    assert passes=={10:[176.01],20:[186.01],30:[]},passes
    print('Test 27 retrospective screening: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test27',type=Path)
    args=p.parse_args()
    synthetic()
    if args.test27: retrospective(args.test27)
