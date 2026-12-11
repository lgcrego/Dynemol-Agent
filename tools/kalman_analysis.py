"""Read completed molecular-Berendsen NPT stages for offline filtering.

No simulation execution or filtering. Archived data require explicit permission
 to rely on the original workflow's active-atom validation.
"""
from pathlib import Path
from dataclasses import asdict, dataclass
import json
import numpy as np
from .analysis import read_series, THERMO, NUCLEAR
from .thermal import read_thermal_metadata, calculate_kinetic_temperatures

OBSERVABLES = ('temperature_com_K', 'temperature_internal_K',
               'density_g_cm3', 'pressure_atm', 'potential_eV_per_molecule')

@dataclass
class Observations:
    time_ps: np.ndarray
    values: np.ndarray
    stage_index: np.ndarray
    stage_names: tuple
    validation_sources: tuple
    columns: tuple = OBSERVABLES


def load_observations(workdir, *, allow_archived_validation=False,
                      records=None, initial_time_ps=0.):
    """Load a contiguous workflow or an explicit contiguous subset of records.

    An explicit initial_time_ps is required for a nonzero time origin.
    The default still loads the entire original workflow.
    """
    root = Path(workdir).resolve()
    history = (json.loads((root / 'workflow_history.json').read_text())
               if records is None else list(records))
    if not isinstance(history, list) or not history:
        raise ValueError('Empty or invalid workflow history')
    times, values, indices, names, sources = [], [], [], [], []
    end = float(initial_time_ps)
    if not np.isfinite(end) or end < 0:
        raise ValueError('Invalid initial simulation time')
    initial_metadata = None
    for i, record in enumerate(history):
        name = record['stage']
        if record['status'] != 'completed' or record.get('simulation_validated') is not True:
            raise ValueError(f'{name}: stage not validated and completed')
        path = (root / record['relative_directory']).resolve()
        if not path.is_relative_to(root) or path == root:
            raise ValueError(f'{name}: invalid stage path')
        start = float(record['start_time_ps'])
        dt = float(record['dt_fs'])
        steps = int(record['steps'])
        duration = float(record['duration_ps'])
        if (not np.isfinite([start, dt, duration]).all() or dt <= 0 or steps <= 0
                or not np.isclose(start, end, rtol=0, atol=1e-9)
                or not np.isclose(duration, steps*dt/1000, rtol=0, atol=1e-9)):
            raise ValueError(f'{name}: invalid stage timing')
        n = read_series(path/'ancillary.trunk/nuclear_dyn.dat', NUCLEAR, dt)
        t = read_series(path/'ancillary.trunk/thermodynamics.dat', THERMO, dt)
        s = n['step']
        if (not np.array_equal(s, t['step']) or len(s) < 2 or s[-1] != steps
                or not np.all(np.diff(s) == s[1]-s[0]) or s[0] != s[1]-s[0]):
            raise ValueError(f'{name}: incomplete or mismatched sampling grids')
        if (not np.array_equal(n['temperature_K'], t['temperature_K'])
                or not np.allclose(n['total_eV'], t['total_eV'], rtol=0, atol=2e-5)
                or not np.allclose(n['total_eV'], n['kinetic_eV']+n['potential_eV'], rtol=0, atol=2e-5)
                or np.any(t['density_g_cm3'] <= 0)):
            raise ValueError(f'{name}: inconsistent or nonphysical ancillary data')
        m = read_thermal_metadata(path)
        if (m is None or m.thermostat_algorithm.lower() != 'berendsen'
                or m.thermostat_type != 'molecular' or m.active_molecules <= 0
                or m.temperature_dof != 3*m.active_molecules
                or m.atomic_dof != 3*m.active_atoms or m.atomic_dof <= m.temperature_dof):
            raise ValueError(f'{name}: unsupported thermal description')
        if initial_metadata is None:
            initial_metadata = asdict(m)
        elif asdict(m) != initial_metadata:
            raise ValueError(f'{name}: thermal metadata changed between stages')
        pdb = path/'input.pdb'
        if pdb.is_file():
            with pdb.open() as f:
                count = sum(line[:6].strip() in ('ATOM', 'HETATM') for line in f)
            source = 'input.pdb'
        elif allow_archived_validation:
            thermal = record.get('analysis', {}).get('thermal', {})
            if thermal.get('status') != 'available' or thermal.get('metadata') != asdict(m):
                raise ValueError(f'{name}: archive metadata not verified by history')
            count = thermal.get('total_atoms')
            source = 'workflow_history.json (archived validation)'
        else:
            raise ValueError(f'{name}: input.pdb missing; archive validation requires opt-in')
        if count != m.active_atoms:
            raise ValueError(f'{name}: active kinetic energy not verified (DYN-007)')
        d = calculate_kinetic_temperatures(n['temperature_K'], n['kinetic_eV'], m,
                                           kinetic_energy_active_only=True)
        z = np.column_stack((d['temperature_com_K'], d['temperature_internal_K'],
                             t['density_g_cm3'], t['pressure_atm'],
                             n['potential_eV']/m.active_molecules))
        if not np.isfinite(z).all():
            raise ValueError(f'{name}: nonfinite observations')
        times.append(start+n['time_ps']); values.append(z)
        indices.append(np.full(len(s), i, dtype=int)); names.append(name); sources.append(source)
        end = start+duration
    time = np.concatenate(times)
    if np.any(np.diff(time) <= 0):
        raise ValueError('Nonmonotonic cumulative timestamps')
    return Observations(time, np.concatenate(values), np.concatenate(indices),
                        tuple(names), tuple(sources))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir')
    parser.add_argument('--allow-archived-validation', action='store_true')
    args = parser.parse_args()
    data = load_observations(args.workdir, allow_archived_validation=args.allow_archived_validation)
    print('Columns:', ', '.join(data.columns))
    for i, name in enumerate(data.stage_names):
        t = data.time_ps[data.stage_index == i]
        print(f'{name}: {len(t)} samples, {t[0]:.3f}–{t[-1]:.3f} ps, interval {t[1]-t[0]:.3f} ps; {data.validation_sources[i]}')
    print('Observation matrix:', data.values.shape)

if __name__ == '__main__':
    main()
