"""Human-readable progress; JSON histories remain the audit record."""
from dataclasses import asdict, is_dataclass

LABELS = {'numerical':'Numerical stability', 'thermal_description':'Thermal description',
          'adequate_duration':'Statistical history', 'temperature':'Molecular temperature',
          'internal_temperature':'Internal temperature', 'density':'Density',
          'pressure':'Pressure', 'potential_energy':'Potential energy',
          'atomic_temperature_consistency':'Atomic temperature consistency'}
FIELDS = {'temperature':('temperature_com_K','K'), 'internal_temperature':('temperature_internal_K','K'),
          'density':('density_g_cm3','g/cm^3'), 'pressure':('pressure_atm','atm'),
          'potential_energy':('potential_eV','eV')}

def statistical_details(key, assessment, criteria, target_temperature=300., target_pressure=1.):
    """Explain the existing screening inequalities; never override the decision."""
    stats = assessment.get('statistics', {})
    field, unit = FIELDS[key]
    # The screening implementation uses temperature_K for molecular temperature.
    if key == 'temperature':
        field = 'temperature_K' if 'temperature_K' in stats else field
    v = stats.get(field, {})
    try:
        mean, drift, se = (v[k] for k in ('mean', 'drift', 'block_se'))
    except KeyError:
        return []
    if key in ('temperature', 'internal_temperature'):
        prefix = 'internal_temperature' if key == 'internal_temperature' else 'temperature'
        error = getattr(criteria, prefix+'_error_K')
        limit = getattr(criteria, prefix+'_drift_K')
        return [('Mean error', abs(mean-target_temperature), error, unit),
                ('Absolute drift', abs(drift), limit, unit),
                ('2 x block SE', 2*se, error, unit)]
    if key == 'pressure':
        limit = criteria.pressure_error_atm
        return [('Mean error', abs(mean-target_pressure), limit, unit),
                ('2 x block SE', 2*se, limit, unit)]
    if key == 'density' and mean > 0:
        limit = criteria.density_relative_drift
        return [('Relative drift', abs(drift)/mean, limit, ''),
                ('Relative 2 x block SE', 2*se/mean, limit, '')]
    if key == 'potential_energy':
        n = (assessment.get('thermal', {}).get('metadata') or {}).get('active_molecules', 0)
        if n > 0:
            limit = criteria.potential_drift_eV_per_molecule
            return [('Absolute drift', abs(drift)/n, limit, 'eV/molecule'),
                    ('2 x block SE', 2*se/n, limit, 'eV/molecule')]
    return []


def failure_details(key, assessment, criteria, target_temperature, target_pressure):
    details = statistical_details(key, assessment, criteria, target_temperature, target_pressure)
    if not details or all(value <= limit for _, value, limit, _ in details):
        return ['    Specific failed condition unavailable; inspect assessment JSON.']
    lines = []
    for name, value, limit, unit in details:
        passed = value <= limit
        suffix = ' '+unit if unit else ''
        lines.append(f"    {name}: {value:.6g}{suffix} {'<=' if passed else '>'} {limit:.6g}{suffix}  {'PASS' if passed else 'FAIL'}")
    return lines


def decision_text(stage, elapsed, assessment, decision, *, criteria=None, target_temperature=300., target_pressure=1.):
    d = asdict(decision) if is_dataclass(decision) else decision
    a = assessment or {}; checks = a.get('checks', {}); stats = a.get('statistics', {})
    lines = [f'\nStage: {stage} | Regime time: {elapsed:g} ps']
    for k,v in checks.items():
        if k == 'adequate_duration':
            w = a.get('window', {})
            if w:
                lines.append(f"  Statistical history: {w['available_ps']:g}/{w['requested_ps']:g} ps" + (' (ready)' if v else ' (collecting)'))
            else:
                lines.append('  Statistical history: '+('ready' if v else 'insufficient'))
            continue
        field, unit = FIELDS.get(k, (None,'')); mean = stats.get(field,{}).get('mean')
        if k == 'temperature' and mean is None:
            mean = stats.get('temperature_K', {}).get('mean')
        value = f': {mean:.6g} {unit}' if mean is not None else ':'
        state = 'PASS' if v else ('NOT CONVERGED' if k in FIELDS else 'FAIL')
        lines.append(f'  {LABELS.get(k,k)}{value}  {state}')
        if not v and k in FIELDS:
            if criteria is None:
                from .equilibration import Criteria
                criteria = Criteria()
            lines.extend(failure_details(k, a, criteria, target_temperature, target_pressure))
    action = d['action']
    if action == 'continue':
        lines.append(f"Decision: Continue for {d['next_duration_ps']:g} ps.")
        if a.get('status') == 'insufficient_duration': lines.append('Reason: Collect sufficient statistical history.')
        else: lines.append('Reason: Outstanding criteria: '+', '.join(LABELS.get(k,k) for k in d['failed_checks'])+'.')
    elif action == 'stop_budget':
        lines.append('Decision: Stop — remaining computational budget cannot accommodate the next segment.')
        if a.get('status') == 'insufficient_duration':
            lines.append('Statistical assessment not yet possible.')
        elif d.get('failed_checks'): lines.append('Outstanding: '+', '.join(LABELS.get(k,k) for k in d['failed_checks'])+'.')
    elif action == 'passes_screening': lines.append('Decision: Stop — all convergence criteria satisfied.')
    elif action == 'physical_intervention': lines.append('Decision: Switch to fine mode. Reason: '+d['reason']+'.')
    else: lines.append('Decision: Stop. Reason: '+d['reason']+'.')
    return '\n'.join(lines)

def print_decision(stage, elapsed, assessment, decision, **kwargs):
    print(decision_text(stage, elapsed, assessment, decision, **kwargs), flush=True)

def print_final(result):
    d = result['decision']
    label = 'Thermalization duration' if 'total_steps' in result else 'Regime duration'
    print(f"\n{label}: {result['final_time_ps']:g} ps", flush=True)
    if 'total_steps' in result: print(f"Integration steps: {result['total_steps']:,}/{result['maximum_steps']:,}", flush=True)
    print('Final outcome: '+{'passes_screening':'Converged', 'stop_budget':'Stopped at computational budget limit; not converged', 'physical_intervention':'Physical intervention requested'}.get(d['action'],d['reason']), flush=True)
    print('Last validated segment: '+result['last_directory'], flush=True)
    if d['action'] == 'stop_budget':
        print('Continuation: extend the validated regime with an explicit additional MD budget.', flush=True)
