"""Conventional analysis of Dynemol MD output (NumPy only)."""
from pathlib import Path
from dataclasses import asdict
from .thermal import read_thermal_metadata, calculate_kinetic_temperatures
import re
import numpy as np

THERMO = ('temperature_K', 'density_g_cm3', 'pressure_atm', 'total_eV')
NUCLEAR = ('temperature_K', 'kinetic_eV', 'potential_eV', 'total_eV')


def read_series(path, columns, dt_fs):
    """Read step number and four physical quantities; time is in ps."""
    if not np.isfinite(dt_fs) or dt_fs <= 0:
        raise ValueError('dt_fs must be positive and finite')
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != len(columns) + 1 or len(a) == 0:
        raise ValueError(f'Unexpected file layout: {path}')
    if not np.isfinite(a).all():
        raise ValueError(f'Nonfinite data: {path}')
    s = a[:, 0]
    if np.any(s < 0) or np.any(s != np.floor(s)) or np.any(np.diff(s) <= 0):
        raise ValueError(f'Invalid or nonmonotonic step numbers: {path}')
    return {'step': s.astype(int), 'time_ps': s * dt_fs / 1000,
            **dict(zip(columns, a[:, 1:].T))}


def read_mm_log(path):
    """Read energy records, retaining Dynemol's original labels and units."""
    records = []
    current = None
    for line in Path(path).read_text().splitlines():
        m = re.match(r'^\s*time\s*:\s*(\S+)\s+ps\s*$', line)
        if m:
            current = {'time_ps': float(m[1])}
            records.append(current)
        elif current is not None and ':' in line:
            key, value = map(str.strip, line.split(':', 1))
            if key in current:
                raise ValueError(f'Duplicate MM log field: {key}')
            try:
                current[key] = float(value.replace('D', 'E').replace('d', 'e'))
            except ValueError as exc:
                raise ValueError(f'Invalid MM log value: {line}') from exc
    if not records:
        raise ValueError(f'No energy records: {path}')
    keys = records[0].keys()
    if any(r.keys() != keys for r in records):
        raise ValueError(f'Inconsistent MM log records: {path}')
    if 'Potential Energy (gmx-like)' not in keys:
        raise ValueError(f'Missing final energy field: {path}')
    result = {k: np.array([r[k] for r in records]) for k in keys}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError(f'Nonfinite MM log data: {path}')
    if np.any(np.diff(result['time_ps']) <= 0):
        raise ValueError(f'Nonmonotonic MM log time: {path}')
    return result


def summarize(time, values, blocks=5, tail_fraction=0.5):
    """Descriptive statistics, linear slope and equal-duration block means."""
    t, y = np.asarray(time), np.asarray(values)
    if len(t) != len(y) or len(t) < 2 or not 0 < tail_fraction <= 1:
        raise ValueError('Invalid time series or tail fraction')
    if blocks < 1 or np.any(np.diff(t) <= 0):
        raise ValueError('Invalid blocks or time ordering')
    # For regularly sampled records, use equal numbers of samples per block.
    if not np.allclose(np.diff(t), np.diff(t)[0]):
        raise ValueError('Irregular sampling: block means require regular sampling')
    start = int(len(y) * (1 - tail_fraction))
    tt, yy = t[start:], y[start:]
    if len(yy) < 2:
        raise ValueError('Too few tail samples')
    parts = np.array_split(np.arange(len(y)), min(blocks, len(y)))
    return {'mean': float(yy.mean()), 'std': float(yy.std(ddof=1)),
            'slope_per_ps': float(np.polyfit(tt - tt.mean(), yy, 1)[0]),
            'blocks': [(float(t[i].mean()), float(y[i].mean())) for i in parts]}


def analyze_files(thermo_path, nuclear_path, log_path, dt_fs, expected_steps,
                  blocks=5, tail_fraction=0.5, energy_tolerance_eV=2e-5):
    """Validate and summarize one MD stage. Does not certify equilibrium."""
    t = read_series(thermo_path, THERMO, dt_fs)
    n = read_series(nuclear_path, NUCLEAR, dt_fs)
    log = read_mm_log(log_path)
    if not np.array_equal(t['step'], n['step']):
        raise ValueError('Ancillary files have different step grids')
    if not np.array_equal(t['temperature_K'], n['temperature_K']):
        raise ValueError('Temperature columns disagree')
    err = float(np.max(np.abs(n['total_eV'] - n['kinetic_eV'] - n['potential_eV'])))
    cross = float(np.max(np.abs(t['total_eV'] - n['total_eV'])))
    duration = expected_steps * dt_fs / 1000
    complete = bool(t['step'][-1] == expected_steps and
                    abs(log['time_ps'][-1] - duration) <= 5.01e-5)
    steps = t['step']
    regular = bool(len(steps) > 1 and np.all(np.diff(steps) == np.diff(steps)[0])
                   and steps[0] in (0, steps[1] - steps[0]))
    if not regular:
        raise ValueError('Missing or irregular ancillary records')
    stats = {k: summarize(t['time_ps'], t[k], blocks, tail_fraction)
             for k in THERMO}
    stats.update({k: summarize(n['time_ps'], n[k], blocks, tail_fraction)
                  for k in ('kinetic_eV', 'potential_eV')})
    return {'samples': len(steps), 'duration_ps': float(t['time_ps'][-1]),
            'mm_records': len(log['time_ps']), 'reached_final_output': complete,
            'energy_error_eV': err, 'cross_file_energy_error_eV': cross,
            'energy_consistent': err <= energy_tolerance_eV and cross <= energy_tolerance_eV,
            'statistics': stats}


def analyze_run(workdir, dt_fs, expected_steps, **kwargs):
    root = Path(workdir)
    return analyze_files(root / 'ancillary.trunk/thermodynamics.dat',
                         root / 'ancillary.trunk/nuclear_dyn.dat',
                         root / 'log.trunk/MM_log.out', dt_fs, expected_steps, **kwargs)


def summarize_stage(workdir, dt_fs, *, tail_fraction=0.5, blocks=5,
                    system_kind=None):
    """Summarize validated stage outputs without rereading the MM log.

    Missing optional series and insufficient samples are reported explicitly.
    Statistics describe relaxation, not equilibrium.
    """
    if not 0 < tail_fraction <= 1 or blocks < 1:
        raise ValueError('Invalid analysis window or block count')
    root = Path(workdir) / 'ancillary.trunk'
    result = {'tail_fraction': tail_fraction, 'block_scope': 'entire_stage',
              'series': {}, 'warnings': [],
              'thermal': {'status': 'unavailable', 'metadata': None,
                          'reason': 'Nuclear time series unavailable'}}
    for name, filename, columns in (
        ('nuclear', 'nuclear_dyn.dat', NUCLEAR),
        ('thermodynamics', 'thermodynamics.dat', THERMO),
    ):
        path = root / filename
        if not path.is_file():
            if name == 'thermodynamics' and (system_kind == 'isolated' or _nvt(workdir)):
                continue                  # Dynemol writes thermodynamics.dat only with a barostat
            result['warnings'].append(f'Missing {filename}')
            continue
        data = read_series(path, columns, dt_fs)
        t = data['time_ps']
        count = len(t) - int(len(t) * (1 - tail_fraction))
        entry = {'samples': len(t), 'tail_samples': count,
                 'first_time_ps': float(t[0]), 'last_time_ps': float(t[-1]),
                 'statistics': {}}
        result['series'][name] = entry
        regular = len(t) > 1 and np.allclose(np.diff(t), np.diff(t)[0])
        if count < 2 or not regular:
            result['warnings'].append(f'{filename}: insufficient tail samples or irregular sampling; statistics omitted')
        for key in columns:
            y = data[key]
            stats = {'first': float(y[0]), 'last': float(y[-1])}
            if count >= 2 and regular:
                stats.update(summarize(t, y, blocks, tail_fraction))
            entry['statistics'][key] = stats
        if name == 'nuclear':
            _summarize_thermal(workdir, data, result, entry, blocks,
                               tail_fraction, regular, count)
    return result


def _nvt(workdir):
    """True when the card sets no barostat (no pressure_relaxation_time line)."""
    card = Path(workdir) / 'card.inpt'
    if not card.is_file():
        return False
    return not any(re.match(r'\s*pressure_relaxation_time\s*=', line.split('!', 1)[0], re.I)
                   for line in card.read_text().splitlines())


def stage_thermal_series(workdir, data):
    """Return metadata diagnostics and derived arrays for verified active systems."""
    metadata = read_thermal_metadata(workdir)
    thermal = {'status': 'unavailable', 'metadata': None}

    def unavailable(message):
        thermal['reason'] = message
        return thermal, {}

    if metadata is None:
        return unavailable('Thermal metadata unavailable; derived temperatures omitted')
    thermal['metadata'] = asdict(metadata)
    if metadata.thermostat_algorithm.lower() != 'berendsen':
        return unavailable('Thermal reconstruction not validated for this thermostat algorithm')
    structure = Path(workdir) / 'input.pdb'
    if not structure.is_file():
        return unavailable('Input structure unavailable; cannot verify active atom count')
    with structure.open() as stream:
        total_atoms = sum(line[:6].strip() in ('ATOM', 'HETATM') for line in stream)
    thermal['total_atoms'] = total_atoms
    if (total_atoms != metadata.active_atoms or
            metadata.atomic_dof != 3 * metadata.active_atoms):
        return unavailable('Active kinetic energy not verified (DYN-007); derived temperatures omitted')
    if (metadata.thermostat_type == 'molecular' and
            metadata.temperature_dof != 3 * metadata.groups):
        return unavailable('Molecular temperature normalization not verified')
    derived = calculate_kinetic_temperatures(
        data['temperature_K'], data['kinetic_eV'], metadata,
        kinetic_energy_active_only=True)
    thermal['status'] = 'available'
    if metadata.thermostat_type == 'atomic':
        thermal['max_temperature_difference_K'] = float(
            np.max(np.abs(derived['temperature_difference_K'])))
    return thermal, derived


def _summarize_thermal(workdir, data, result, entry, blocks,
                       tail_fraction, regular, count):
    thermal, derived = stage_thermal_series(workdir, data)
    result['thermal'] = thermal
    if thermal['status'] != 'available':
        result['warnings'].append(thermal['reason'])
        return
    for key, y in derived.items():
        if key == 'temperature_reported_K':
            continue
        stats = {'first': float(y[0]), 'last': float(y[-1])}
        if count >= 2 and regular:
            stats.update(summarize(data['time_ps'], y, blocks, tail_fraction))
        entry['statistics'][key] = stats
    if thermal.get('max_temperature_difference_K', 0.) >= 0.1:
        result['warnings'].append('Atomic temperature discrepancy exceeds provisional 0.1 K tolerance')
