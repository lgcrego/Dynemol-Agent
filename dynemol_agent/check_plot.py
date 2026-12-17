"""Figure of a production check: monitored quantities, their spread and the acceptance bands.

One panel per screened quantity (COM and internal temperature, density, pressure,
potential energy per molecule):
  grey line     logged samples
  dots          means of the five assessment blocks, with the fitted drift line and,
                shaded red, the drift's +- 2 sigma (noise) range
  blue band     check mean +- 2 block standard errors
  green band    acceptance band of the screening criterion (see below)
  dashed line   mean of the thermalization window the check is compared with
The panel title gives PASS/FAIL of that criterion and the numbers it was judged on.

Acceptance bands (dynemol_agent.equilibration.Criteria):
  COM T         target +- error limit (|mean - target| and |drift| must not exceed it)
  internal T    target +- max(5 K, 2 SE), capped at 10 K; mean only (consistency check)
  pressure      target +- error limit
  density       mean +- relative drift limit (|drift| / mean must not exceed it)
  potential     mean +- drift limit per molecule
"""
from pathlib import Path

import numpy as np

from .equilibration import Criteria

PANELS = (  # column in RollingAssessment.values, statistics key, check key, label, unit
    (0, 'temperature_com_K', 'temperature', 'COM temperature', 'K'),
    (1, 'temperature_internal_K', 'internal_temperature', 'Internal temperature', 'K'),
    (2, 'density_g_cm3', 'density', 'Density', 'g/cm$^3$'),
    (3, 'pressure_atm', 'pressure', 'Pressure', 'atm'),
    (4, 'potential_eV', 'potential_energy', 'Potential energy per molecule', 'eV'),
)


def _band(check_key, stats, target_T, target_P, n_molecules, c):
    """(low, high, label) of the acceptance band, in the plotted units."""
    m = stats['mean']
    if check_key == 'temperature':
        return target_T - c.temperature_error_K, target_T + c.temperature_error_K, \
            f'target {target_T:g} ± {c.temperature_error_K:g} K'
    if check_key == 'internal_temperature':
        return target_T - c.internal_temperature_error_K, target_T + c.internal_temperature_error_K, \
            f'target {target_T:g} ± {c.internal_temperature_error_K:g} K'
    if check_key == 'pressure':
        return target_P - c.pressure_error_atm, target_P + c.pressure_error_atm, \
            f'target {target_P:g} ± {c.pressure_error_atm:g} atm'
    if check_key == 'density':
        h = c.density_relative_drift*m
        return m - h, m + h, f'mean ± {100*c.density_relative_drift:g}% (drift limit)'
    h = c.potential_drift_eV_per_molecule
    m = m/n_molecules
    return m - h, m + h, f'mean ± {h:g} eV (drift limit)'


def plot_check(png, time_ps, values, assessment, *, reference=None, n_molecules,
               target_temperature, target_pressure, title, criteria=Criteria()):
    """Write the figure to `png` and return its path."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = np.asarray(time_ps, float)
    z = np.asarray(values, float)
    stats, checks = assessment['statistics'], assessment['checks']
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(11, 13), sharex=True)
    for ax, (col, key, check_key, label, unit) in zip(axes, PANELS):
        s = stats[key]
        scale = n_molecules if key == 'potential_eV' else 1.
        if check_key not in checks:      # atomic thermostat: column 1 is the atomic temperature
            ax.plot(t, z[:, col], color='0.55', lw=.6)
            ax.set_title('Atomic temperature: not screened separately (atomic thermostat)',
                         fontsize=10, loc='left')
            ax.set_ylabel(unit)
            ax.grid(alpha=.25)
            continue
        if check_key == 'temperature' and 'internal_temperature' not in checks:
            label = 'Temperature (atomic thermostat)'   # statistics hold the total energy
        y = z[:, col]
        mean, se2 = s['mean']/scale, 2*s['block_se']/scale
        blocks = np.asarray(s['block_means'])/scale
        edges = np.linspace(t[0], t[-1], len(blocks)+1)
        centres = (edges[:-1]+edges[1:])/2
        low, high, band_label = _band(check_key, s, target_temperature, target_pressure, n_molecules, criteria)
        mean_test = assessment.get('details', {}).get(check_key, {}).get('mean')
        if check_key == 'internal_temperature' and mean_test:      # statistical tolerance, mean only
            low, high = target_temperature - mean_test['limit'], target_temperature + mean_test['limit']
            band_label = (f'target {target_temperature:g} ± {mean_test["limit"]:.3g} K '
                          + (f'(for the {mean_test["span_ps"]:g} ps mean with the window, '
                             f'{mean_test["value"]:.1f} K; drift tested)' if mean_test.get('span_ps')
                             else '(mean only; no drift test)'))

        ax.axhspan(low, high, color='tab:green', alpha=.12, lw=0,
                   label=f'acceptance (for the mean and drift):\n{band_label}')
        ax.plot(t, y, color='0.55', lw=.6, label='samples')
        ax.axhspan(mean-se2, mean+se2, color='tab:blue', alpha=.25, lw=0, label='check mean ± 2 SE')
        ax.axhline(mean, color='tab:blue', lw=1)
        ax.plot(centres, blocks, 'o', color='tab:blue', ms=5, label='block means')
        slope = s['drift']/scale/(centres[-1]-centres[0])
        sig = s.get('drift_sigma')
        noise = '' if sig is None else f' ± {2*sig/scale:.2g} (2σ)'
        ax.plot(centres, mean + slope*(centres-centres.mean()), color='tab:red', lw=1.2,
                label=f'drift {s["drift"]/scale:+.3g}{noise} {unit.replace("$^3$", "³")}')
        if sig:
            # fitted line +- 2 sigma of the drift, pivoting about the window centre
            half = (centres-centres.mean())/(centres[-1]-centres[0])
            ax.fill_between(centres, mean + (slope*(centres[-1]-centres[0]) - 2*sig/scale)*half,
                            mean + (slope*(centres[-1]-centres[0]) + 2*sig/scale)*half,
                            color='tab:red', alpha=.12, lw=0)
        if reference is not None and key in reference.get('statistics', {}):
            ax.axhline(reference['statistics'][key]['mean']/scale, color='k', ls='--', lw=1,
                       label='thermalization window mean')
        verdict = 'PASS' if checks.get(check_key) else 'FAIL'
        ax.set_title(f'{label}: {verdict}   mean {mean:.4g}, 2 SE {se2:.2g}, '
                     f'drift {s["drift"]/scale:+.3g}{noise}', fontsize=10,
                     color='black' if verdict == 'PASS' else 'tab:red', loc='left')
        ax.set_ylabel(unit)
        ax.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(1.01, 1.), framealpha=.9)
        ax.grid(alpha=.25)
    axes[-1].set_xlabel('time (ps)')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .985))
    png = Path(png)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png
