"""Regression against the preserved Test 26 reference dataset."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.kalman_analysis import load_observations


def main():
    p = argparse.ArgumentParser()
    p.add_argument('workdir', nargs='?', default='simulations/test26')
    p.add_argument('--allow-archived-validation', action='store_true')
    a = p.parse_args()
    d = load_observations(a.workdir, allow_archived_validation=a.allow_archived_validation)
    assert d.values.shape == (8210, 5)
    assert np.array_equal(np.bincount(d.stage_index), [10,200,1000,2000,2500,2500])
    np.testing.assert_allclose(d.time_ps[[0,-1]], [.001,131.01])
    assert np.all(np.diff(d.time_ps)>0)
    print('sample_counts_and_timestamps: PASS')
    h = json.loads((Path(a.workdir)/'workflow_history.json').read_text())
    for i,r in enumerate(h):
        t = d.time_ps[d.stage_index==i]
        np.testing.assert_allclose(np.diff(t), [0.001,0.005,0.01,0.01,0.02,0.02][i], atol=1e-10)
        z = d.values[d.stage_index==i]; tail = z[len(z)//2:]
        n=r['analysis']['series']['nuclear']['statistics']; th=r['analysis']['series']['thermodynamics']['statistics']
        expected=[n['temperature_com_K']['mean'],n['temperature_internal_K']['mean'],th['density_g_cm3']['mean'],th['pressure_atm']['mean'],n['potential_eV']['mean']/100]
        np.testing.assert_allclose(tail.mean(axis=0),expected,rtol=1e-8,atol=1e-7)
    print('stage_intervals_and_history_means: PASS')
    print('All Kalman data interface tests passed.')

if __name__ == '__main__':
    main()
