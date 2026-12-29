"""summarize_stage on archived Dynemol stages (skipped without them)."""
from pathlib import Path
import pytest

ARCHIVE = Path(__file__).resolve().parents[1] / 'simulations'   # archived runs, not in Git


def archived(relative):
    path = ARCHIVE / relative
    if not path.is_dir():
        pytest.skip(f'archived run {relative} not present (simulations/ is local, not in Git)')
    return path
import json
import shutil

from dynemol_agent.analysis import summarize_stage


@pytest.mark.parametrize('relative, dt, kind, mode', [
    ('test24/stage_01', 0.01, 'periodic', 'molecular'),
    ('test25/stage_01', 0.1, 'isolated', 'atomic'),
])
def test_stage_with_thermal_metadata(relative, dt, kind, mode):
    report = summarize_stage(archived(relative), dt, system_kind=kind)
    thermal = report['thermal']
    assert thermal['status'] == 'available', thermal
    assert thermal['metadata']['thermostat_type'] == mode
    stats = report['series']['nuclear']['statistics']
    assert 'temperature_atomic_K' in stats
    if mode == 'molecular':
        assert 'temperature_com_K' in stats and 'temperature_internal_K' in stats
    else:
        assert 'temperature_internal_K' not in stats
        assert thermal['max_temperature_difference_K'] < 0.1
    json.dumps(report, allow_nan=False)


def test_legacy_stage_without_metadata():
    report = summarize_stage(archived('test22/stage_01_quench'), 0.01, system_kind='periodic')
    assert report['thermal']['status'] == 'unavailable'
    assert 'temperature_atomic_K' not in report['series']['nuclear']['statistics']


def test_unverified_active_kinetic_energy(tmp_path):
    """A frozen atom (active_atoms != all) must not be trusted (DYN-007); works on a copy."""
    molecular = archived('test24/stage_01')
    for rel in ('input.pdb', 'log.trunk/thermal_metadata.dat', 'ancillary.trunk/nuclear_dyn.dat'):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(molecular / rel, dest)
    path = tmp_path / 'log.trunk/thermal_metadata.dat'
    text = path.read_text()
    assert 'active_atoms = 600' in text and 'atomic_dof = 1800' in text
    path.write_text(text.replace('active_atoms = 600', 'active_atoms = 599')
                        .replace('atomic_dof = 1800', 'atomic_dof = 1797'))
    report = summarize_stage(tmp_path, 0.01, system_kind='periodic')
    assert report['thermal']['status'] == 'unavailable'
    assert 'DYN-007' in report['thermal']['reason']
    assert 'temperature_atomic_K' not in report['series']['nuclear']['statistics']
