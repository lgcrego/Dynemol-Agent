"""Plain-text console report of thermalization: one table per assessment window.

Only formatting lives here; the numbers and pass/fail come from the assessment
(dynemol_agent.equilibration.criterion_details), so the report cannot disagree with the decision.
"""
from datetime import datetime
import os
from pathlib import Path

ROWS = (  # check key, statistics key, label, unit, decimals
    ('temperature', 'temperature_com_K', 'T COM', 'K', 1),
    ('internal_temperature', 'temperature_internal_K', 'T internal', 'K', 1),
    ('pressure', 'pressure_atm', 'pressure', 'atm', 3),
    ('density', 'density_g_cm3', 'density', 'g/cm3', 4),
    ('potential_energy', 'potential_eV', 'E pot', 'eV/mol', 4),
)
NAMES = dict(temperature='T COM', internal_temperature='T internal', pressure='pressure',
             density='density', potential_energy='E pot', adequate_duration='duration')
RULE = '-'*96


def out(text=''):
    print(text, flush=True)


def local_time(iso=None):
    t = datetime.fromisoformat(iso) if iso else datetime.now().astimezone()
    return t.astimezone().strftime('%Y-%m-%d %H:%M:%S')


def short(path):
    """Path relative to the working directory when it lies below it."""
    path = Path(path)
    try:
        rel = os.path.relpath(path)
        return rel if not rel.startswith('..') else str(path)
    except ValueError:
        return str(path)


def section(title, when=None):
    out()
    out(f'=== {title} ' + '='*max(3, 78-len(title)) + (f'  {local_time(when)}' if when is not None else ''))


def regime(label, r, extra=''):
    out(f'{label:<12}{r.duration_ps:>5g} ps  {r.steps():>9,} steps   dt {r.dt_fs:g} fs   '
        f'tau_T {r.thermostat_ps:g} ps   tau_P {r.barostat_ps:g} ps{extra}')


def _num(x, digits=4):
    return f'{x:.{digits}g}'


def _failed_tests(details):
    """['T internal: mean, drift', ...]: failing sub-tests grouped by quantity."""
    out_ = []
    for k, tests in details.items():
        bad = [t for t, v in tests.items() if not v['ok']]
        if bad:
            out_.append(f'{NAMES.get(k, k)}: {", ".join(bad)}')
    return out_


def verdict(assessment):
    if assessment['status'] == 'passes_screening':
        return 'PASS'
    details = assessment.get('details')
    failing = (_failed_tests(details) if details else
               [NAMES.get(k, k) for k, v in assessment['checks'].items() if not v])
    return 'continue (' + '; '.join(failing) + ')' if failing else assessment['status']


def table(assessment, n_molecules):
    """The window table: mean against target, 2 SE, drift against its limit and its noise."""
    stats, details = assessment['statistics'], assessment.get('details', {})
    out(f'    {"":<17}{"mean":>10} {"target":>11} {"2 SE":>9}  {"drift":>9} {"2σ noise":>9} '
        f'{"limit":>7}   result')
    atomic = 'internal_temperature' not in details     # atomic thermostat: one temperature
    for check, key, label, unit, dec in ROWS:
        s, d = stats.get(key), details.get(check)
        if s is None or d is None:
            continue
        if atomic and check == 'temperature':
            label = 'T'
        rel = check == 'density'
        per = n_molecules if check == 'potential_energy' else 1.
        num = lambda x, sign='': f'{x:{sign}.{dec}f}'
        pct = lambda x, sign='': f'{100*x:{sign}.3f}%'
        target = (f'{d["mean"]["target"]:g} ± {d["mean"]["limit"]:.3g}' if 'mean' in d else '-')
        se2_value = d['precision']['value'] if 'precision' in d else d['mean']['two_se']
        se2 = pct(se2_value) if rel else num(se2_value)
        if 'drift' in d:
            dr = d['drift']
            f = pct if rel else num
            drift_txt = f(dr['value'], '+')
            sig_txt = f(dr['k']*dr['sigma']) if dr['k'] else '-'
            limit_txt = f'{100*dr["limit"]:g}%' if rel else f'{dr["limit"]:g}'
        else:
            drift_txt = sig_txt = limit_txt = '-'
        bad = [t for t, v in d.items() if not v['ok']]
        result = ('ok' + (' (drift within noise)' if d.get('drift', {}).get('by_noise') else '')
                  if not bad else 'FAIL: ' + ', '.join(bad))
        mean_value = s['mean']/per
        span = d.get('mean', {}).get('span_ps')
        if span:                       # internal T in the production check: mean with the window
            mean_value = d['mean']['value']
            result += f'   ({span:g} ps mean; check alone {d["mean"]["check_mean"]:.1f})'
        out(f'    {label + " (" + unit + ")":<17}{num(mean_value):>10} {target:>11} {se2:>9}  '
            f'{drift_txt:>9} {sig_txt:>9} {limit_txt:>7}   {result}')


def window(name, span, window_span, assessment, n_molecules, note=None):
    out()
    out(f'  {name}  |  {span}, window {window_span}  |  {verdict(assessment)}')
    table(assessment, n_molecules)
    if note:
        out(f'    {note}')


def shifts(shift, n_molecules, atomic=False):
    labels = dict(temperature_com_K=('T' if atomic else 'T COM', 'K', 1, '{:+.2f} ± {:.2f}'),
                  temperature_internal_K=('T internal', 'K', 1, '{:+.2f} ± {:.2f}'),
                  pressure_atm=('pressure', 'atm', 1, '{:+.3f} ± {:.3f}'),
                  density_g_cm3=('density', 'g/cm3', 1, '{:+.5f} ± {:.5f}'),
                  potential_eV=('E pot', 'eV/mol', n_molecules, '{:+.4f} ± {:.4f}'))
    out('    shift from the thermalization window (check - window, ± combined 2 SE):')
    for key, (label, unit, per, fmt) in labels.items():
        if atomic and key == 'temperature_internal_K':
            continue                     # atomic thermostat: a single temperature
        if key in shift:
            d = shift[key]
            flag = '' if abs(d['delta']) <= d['combined_two_se'] else '   (outside the uncertainty)'
            out(f'      {label + " (" + unit + ")":<18}{fmt.format(d["delta"]/per, d["combined_two_se"]/per)}{flag}')


def preparation(m, root):
    """Short summary of preparation.json."""
    species = m.get('species') or [dict(residue=m['residue'], count=m['count'],
                                         atoms_per_molecule=m['atoms_per_molecule'])]
    d = m['distances']
    rows = [('species', ', '.join(f'{s["residue"]} x {s["count"]} ({s["atoms_per_molecule"]} atoms)'
                                  for s in species) + (f'; {m["center"]} fixed at the centre'
                                                       if m.get('center') else '')),
            ('box', (f'{m["box_A"][0]:.3f} A' if len(set(m['box_A'])) == 1
                     else ' x '.join(f'{x:.3f}' for x in m['box_A']) + ' A')
                    + f', density {m["realized_density_g_cm3"]:.4f} g/cm3 '
                    + (f'(reference {m["reference_density_g_cm3"]:g})' if m.get('reference_density_g_cm3')
                       else f'(from {short(m["structure_source"])})' if m.get('structure_source') else '')),
            ('net charge', f'{m["net_charge"]:+.1e} e'),
            ('closest contact', f'{d["minimum_distance"]:.2f} A ({"-".join(d["atom_types"])}, '
                                f'molecules {d["residues"][0]} and {d["residues"][1]})'),
            ('record', short(Path(root)/'preparation.json'))]
    for label, value in rows:
        out(f'    {label:<19}{value}')


def result_block(rows, header=True):
    if header:
        out()
        out('  Result')
    for label, value in rows:
        out(f'    {label:<19}{value}')
