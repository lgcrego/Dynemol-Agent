"""Workflow figures from a synthetic two-stage run (no MD, no archived data)."""
import json

import numpy as np
import pytest

from test_extended_equilibration import fixture
from dynemol_agent.visualization import collect_stages, generate_figures


def run(root, kind):
    """Two contiguous completed stages of 40 ps (fixture: 200 samples every 1000 steps at 0.2 fs)."""
    root.mkdir()
    history = []
    for k, name in enumerate(('stage_01', 'stage_02')):
        steps = fixture(root / name, kind=kind)
        history.append(dict(stage=name, status='completed', dt_fs=0.2, steps=steps,
                            duration_ps=steps * 0.2 / 1000, start_time_ps=40.0 * k))
    (root / 'workflow_history.json').write_text(json.dumps(history))


@pytest.mark.parametrize('kind', ['molecular', 'atomic'])
def test_figures(tmp_path, kind):
    root = tmp_path / kind
    run(root, kind)
    stages = collect_stages(root)
    assert [s['name'] for s in stages] == ['stage_01', 'stage_02']
    assert np.isclose(stages[0]['end'], 40.0) and np.isclose(stages[1]['end'], 80.0)
    for stage in stages:
        for time, values in stage['series'].values():
            assert len(time) == len(values)
            assert np.all(time >= stage['start'] - 1e-9) and np.all(time <= stage['end'] + 1e-9)
    files = generate_figures(root, dpi=60)
    names = {p.stem for p in files}
    assert {'temperature', 'kinetic_energy', 'potential_energy', 'total_energy'} <= names
    if kind == 'molecular':
        assert 'temperature_internal_K' in stages[0]['series']
        assert 'kinetic_components' in names
    else:
        assert 'temperature_atomic_K' in stages[0]['series']
        assert 'kinetic_components' not in names
    assert all(p.stat().st_size > 0 for p in files)


def test_noncontiguous_stages_are_refused(tmp_path):
    run(tmp_path / 'r', 'atomic')
    history = json.loads((tmp_path / 'r/workflow_history.json').read_text())
    history[1]['start_time_ps'] = 50.0
    (tmp_path / 'r/workflow_history.json').write_text(json.dumps(history))
    with pytest.raises(ValueError, match='Noncontiguous'):
        collect_stages(tmp_path / 'r')
