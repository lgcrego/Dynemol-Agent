"""Conserved momenta in the temperature normalization (Dynemol conserved_dof)."""
import numpy as np
import pytest

from dynemol_agent.thermal import KB_EV, calculate_kinetic_temperatures, read_thermal_metadata


def metadata(tmp_path, kind, temperature_dof, atomic_dof, conserved=None, groups=None):
    lines = ['thermostat_algorithm = Berendsen', f'thermostat_type = {kind}',
             f'temperature_dof = {temperature_dof}', f'atomic_dof = {atomic_dof}']
    if conserved is not None:
        lines.append(f'conserved_dof = {conserved}')
    lines += [f'active_atoms = {atomic_dof // 3}', f'active_molecules = {groups or 1}']
    if groups:
        lines.append(f'thermal_groups = {groups}')
    (tmp_path / 'log.trunk').mkdir(exist_ok=True)
    (tmp_path / 'log.trunk/thermal_metadata.dat').write_text('\n'.join(lines) + '\n')
    return read_thermal_metadata(tmp_path)


def test_older_runs_have_no_conserved_dof(tmp_path):
    m = metadata(tmp_path, 'atomic', 432, 432)
    assert m.conserved_dof == 0 and m.thermostat_dof == 432


def test_atomic_temperature_uses_3n_minus_3(tmp_path):
    m = metadata(tmp_path, 'atomic', 432, 432, conserved=3)
    T = np.array([300.0])
    E = 0.5 * 429 * KB_EV * T            # what Dynemol reports for 3N - 3
    out = calculate_kinetic_temperatures(T, E, m, kinetic_energy_active_only=True)
    assert np.allclose(out['temperature_difference_K'], 0, atol=1e-9)


def test_molecular_split_removes_conserved_modes_from_the_groups(tmp_path):
    groups, atoms = 400, 2400
    m = metadata(tmp_path, 'molecular', 3 * groups, 3 * atoms, conserved=3, groups=groups)
    T_com, T_int = 300.0, 310.0
    E = 0.5 * KB_EV * ((3 * groups - 3) * T_com + (3 * atoms - 3 * groups) * T_int)
    out = calculate_kinetic_temperatures(np.array([T_com]), np.array([E]), m,
                                         kinetic_energy_active_only=True)
    assert np.isclose(out['temperature_internal_K'][0], T_int)
    T_all = ((3 * groups - 3) * T_com + (3 * atoms - 3 * groups) * T_int) / (3 * atoms - 3)
    assert np.isclose(out['temperature_atomic_K'][0], T_all)


def test_invalid_conserved_dof(tmp_path):
    with pytest.raises(ValueError, match='conserved'):
        metadata(tmp_path, 'atomic', 6, 6, conserved=6)
