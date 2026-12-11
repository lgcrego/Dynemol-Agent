"""Optional, headless graphical post-processing of completed MD stages."""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from .analysis import read_series, NUCLEAR, THERMO
from .thermal import read_thermal_metadata, calculate_kinetic_temperatures


def _target(card, key):
    for line in card.splitlines():
        lhs, sep, rhs = line.split('!', 1)[0].partition('=')
        if sep and lhs.strip().lower() == key:
            value = float(rhs.strip().lower().replace('d', 'e'))
            if np.isfinite(value):
                return value
    return None


def collect_stages(workdir):
    """Read raw data, retaining independent sample grids and stage boundaries."""
    root = Path(workdir).resolve()
    history = json.loads((root / 'workflow_history.json').read_text())
    stages = []
    offset = float(history[0].get("start_time_ps", 0.0)) if history else 0.0
    for record in history:
        if record['status'] != 'completed':
            break
        relative = record.get('relative_directory', record['stage'])
        directory = (root / relative).resolve()
        if not directory.is_relative_to(root) or directory == root:
            raise ValueError(f'Invalid stage directory: {relative}')
        start = float(record.get('start_time_ps', offset))
        duration = float(record['duration_ps'])
        dt = float(record['dt_fs'])
        if not np.isfinite([start, duration, dt]).all() or duration <= 0 or dt <= 0:
            raise ValueError('Invalid stage timing')
        if not np.isclose(start, offset, rtol=0, atol=1e-9):
            raise ValueError('Noncontiguous stage timing')
        stage = dict(name=record['stage'], start=start, end=start+duration,
                     series={}, targets={})
        card = record.get('effective_card', '')
        if not card and (directory / 'card.inpt').is_file():
            card = (directory / 'card.inpt').read_text()
        for key in ('temperature', 'pressure'):
            stage['targets'][key] = _target(card, key)
        for filename, columns in [('nuclear_dyn.dat', NUCLEAR), ('thermodynamics.dat', THERMO)]:
            path = directory / 'ancillary.trunk' / filename
            if not path.is_file():
                warnings.warn(f'Missing {path}; corresponding curves omitted')
                continue
            data = read_series(path, columns, dt)
            t = data['time_ps'] + start
            if t[-1] > stage['end'] + 1e-9:
                raise ValueError(f'Samples beyond stage end: {path}')
            for key in columns:
                stage['series'].setdefault(key, (t, data[key]))
            if filename != 'nuclear_dyn.dat':
                continue
            metadata = read_thermal_metadata(directory)
            if metadata is None:
                continue
            pdb = directory / 'input.pdb'
            count = 0
            if pdb.is_file():
                with pdb.open() as stream:
                    count = sum(line[:6].strip() in ('ATOM', 'HETATM') for line in stream)
            if (metadata.thermostat_algorithm.lower() != 'berendsen'
                or count != metadata.active_atoms
                or metadata.atomic_dof != 3 * metadata.active_atoms
                or (metadata.thermostat_type == 'molecular' and
                    metadata.temperature_dof != 3 * metadata.active_molecules)):
                warnings.warn(f'{relative}: thermal reconstruction not verified; omitted')
                continue
            derived = calculate_kinetic_temperatures(data['temperature_K'], data['kinetic_eV'],
                                                    metadata, kinetic_energy_active_only=True)
            for key, values in derived.items():
                stage['series'][key] = (t, values)
        stages.append(stage)
        offset = stage['end']
    if not stages or not any(s['series'] for s in stages):
        raise ValueError('No completed stages with numerical data')
    return stages


def generate_figures(workdir, *, file_format='png', dpi=300):
    """Generate cumulative plots; never launch a simulation or modify raw data."""
    if file_format not in ('png', 'pdf', 'svg') or dpi <= 0:
        raise ValueError('Invalid format or dpi')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stages = collect_stages(workdir)
    output = Path(workdir) / 'analysis'
    output.mkdir(exist_ok=True)
    temperatures = [('temperature_K', 'Reported', 'C0'),
                    ('temperature_atomic_K', 'Atomic (from KE)', 'C2'),
                    ('temperature_internal_K', 'Internal', 'C1')]
    specs = [('temperature', 'Temperature (K)', temperatures, 'temperature', False),
             ('temperature_log', 'Temperature (K)', temperatures, 'temperature', True),
             ('pressure', 'Pressure (atm)', [('pressure_atm', 'Pressure', 'C0')], 'pressure', False),
             ('density', 'Density (g/cm³)', [('density_g_cm3', 'Density', 'C0')], None, False),
             ('total_energy', 'Total energy (eV)', [('total_eV', 'Total', 'C0')], None, False),
             ('potential_energy', 'Potential energy (eV)', [('potential_eV', 'Potential', 'C0')], None, False),
             ('kinetic_energy', 'Kinetic energy (eV)', [('kinetic_eV', 'Atomic', 'C0')], None, False),
             ('kinetic_components', 'Kinetic energy (eV)', [('kinetic_com_eV', 'COM', 'C0'),
                ('kinetic_internal_eV', 'Internal', 'C1')], None, False)]
    paths = []
    for name, ylabel, curves, target, logarithmic in specs:
        if logarithmic and not any('temperature_internal_K' in s['series'] for s in stages):
            continue
        fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
        used = set()
        plotted = False
        for i, stage in enumerate(stages):
            ax.axvspan(stage['start'], stage['end'], color='C7' if i%2 else 'C0', alpha=.07)
            if i:
                ax.axvline(stage['start'], color='0.5', linestyle='--', linewidth=.8)
            for key, label, color in curves:
                if key not in stage['series']:
                    continue
                t, y = stage['series'][key]
                if key == 'temperature_K' and 'temperature_com_K' in stage['series']:
                    label = 'Reported (COM)'
                elif key == 'temperature_K' and 'temperature_atomic_K' in stage['series']:
                    label = 'Reported (atomic)'
                if logarithmic:
                    y = np.where(y > 0, y, np.nan)
                    if not np.isfinite(y).any():
                        continue
                ax.plot(t, y, color=color, lw=1.15, marker='.' if len(t)<3 else None,
                        label=label if label not in used else None)
                used.add(label)
                plotted = True
            value = stage['targets'].get(target)
            if value is not None and (not logarithmic or value > 0):
                ax.hlines(value, stage['start'], stage['end'], color='0.35', linestyle=':',
                          label='Target' if 'Target' not in used else None)
                used.add('Target')
        if not plotted:
            plt.close(fig)
            continue
        if logarithmic:
            ax.set_yscale('log')
        ax.set(xlabel='Cumulative simulation time (ps)', ylabel=ylabel,
               xlim=(stages[0]['start'], stages[-1]['end']))
        ax.grid(alpha=.2)
        ax.legend(loc='best', fontsize=9)
        # Number stages rather than squeezing long labels into short quench spans.
        legend = ' | '.join(f'{i+1}: {s["name"]}' for i,s in enumerate(stages))
        ax.set_title(legend, fontsize=9, wrap=True)
        for i,s in enumerate(stages):
            ax.text((s['start']+s['end'])/2, .98, str(i+1), transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8, color='0.35')
        path = output / f'{name}.{file_format}'
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir')
    parser.add_argument('--format', choices=['png', 'pdf', 'svg'], default='png')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    for path in generate_figures(args.workdir, file_format=args.format, dpi=args.dpi):
        print(path)


if __name__ == '__main__':
    main()
