"""summarize_stage on synthetic stages: thermal statistics per thermostat mode, legacy
stages without metadata, and the DYN-007 guard for frozen atoms."""
import json

import pytest

from test_extended_equilibration import fixture
from dynemol_agent.analysis import summarize_stage


@pytest.mark.parametrize('kind', ['molecular', 'atomic'])
def test_stage_with_thermal_metadata(tmp_path, kind):
    root = tmp_path / kind
    fixture(root, kind=kind)
    report = summarize_stage(root, 0.2, system_kind='periodic')
    thermal = report['thermal']
    assert thermal['status'] == 'available', thermal
    assert thermal['metadata']['thermostat_type'] == kind
    stats = report['series']['nuclear']['statistics']
    assert 'temperature_atomic_K' in stats
    if kind == 'molecular':
        assert 'temperature_com_K' in stats and 'temperature_internal_K' in stats
    else:
        assert 'temperature_internal_K' not in stats
        assert thermal['max_temperature_difference_K'] < 0.1
    json.dumps(report, allow_nan=False)


def test_legacy_stage_without_metadata(tmp_path):
    fixture(tmp_path / 'legacy', kind=None)
    report = summarize_stage(tmp_path / 'legacy', 0.2, system_kind='periodic')
    assert report['thermal']['status'] == 'unavailable'
    assert 'temperature_atomic_K' not in report['series']['nuclear']['statistics']


def test_frozen_atoms_are_not_trusted(tmp_path):
    """active_atoms below the atom count: the active kinetic energy is unverified (DYN-007)."""
    fixture(tmp_path / 'frozen', frozen=True)
    report = summarize_stage(tmp_path / 'frozen', 0.2, system_kind='periodic')
    assert report['thermal']['status'] == 'unavailable'
    assert 'DYN-007' in report['thermal']['reason']
    assert 'temperature_atomic_K' not in report['series']['nuclear']['statistics']
