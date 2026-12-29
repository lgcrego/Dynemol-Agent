"""Kinetic temperature reconstruction on archived Dynemol runs (skipped without them)."""
from pathlib import Path
import pytest

ARCHIVE = Path(__file__).resolve().parents[1] / 'simulations'   # archived runs, not in Git


def archived(relative):
    path = ARCHIVE / relative
    if not path.is_dir():
        pytest.skip(f'archived run {relative} not present (simulations/ is local, not in Git)')
    return path
import numpy as np

from dynemol_agent.analysis import read_series, NUCLEAR
from dynemol_agent.thermal import read_thermal_metadata, calculate_kinetic_temperatures


def check_system(workdir, dt_fs, expected_type):
    metadata = read_thermal_metadata(workdir)
    assert metadata is not None
    assert metadata.thermostat_type == expected_type
    data = read_series(workdir / 'ancillary.trunk/nuclear_dyn.dat', NUCLEAR, dt_fs)
    result = calculate_kinetic_temperatures(data['temperature_K'], data['kinetic_eV'], metadata,
                                            kinetic_energy_active_only=True)
    if metadata.thermostat_type == 'atomic':
        assert np.max(np.abs(result['temperature_difference_K'])) < 0.1, \
            'atomic temperature and kinetic energy disagree'
    else:
        reconstructed = result['kinetic_com_eV'] + result['kinetic_internal_eV']
        assert np.allclose(reconstructed, data['kinetic_eV'], rtol=0.0, atol=1.0e-5)


def test_molecular_thermostat_run():
    check_system(archived('test24/stage_01'), dt_fs=0.01, expected_type='molecular')


def test_atomic_thermostat_run():
    check_system(archived('test25/stage_01'), dt_fs=0.1, expected_type='atomic')
