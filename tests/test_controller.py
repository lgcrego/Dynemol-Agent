"""Standalone regression tests; no MD or NumPy required."""
from tools.controller import decide, Policy


def main():
    checks = dict.fromkeys(('numerical','thermal_description','adequate_duration',
                            'temperature','density','pressure','potential_energy',
                            'internal_temperature'), True)
    thermal = dict(status='available', metadata=dict(thermostat_type='molecular',
                                                    atomic_dof=1800, temperature_dof=300))
    def run(status='passes_screening', changes=None, **kw):
        c = checks.copy(); c.update(changes or {})
        args = dict(simulation_validated=True, elapsed_ps=131.01, density_range=(.73,.75))
        args.update(kw)
        return decide(dict(status=status, checks=c, thermal=thermal), **args)
    cases = [
        ('equilibrated', run(), 'passes_screening'),
        ('internal_relaxation', run('continue_relaxation', {'internal_temperature':False}), 'continue'),
        ('short_segment', run('insufficient_duration', {'adequate_duration':False}), 'continue'),
        ('bad_execution', run(simulation_validated=False), 'stop_validation'),
        ('density_guard', run(density_range=(.29,.75)), 'stop_validation'),
        ('nonfinite_density', run(density_range=(.73,float('nan'))), 'stop_validation'),
        ('legacy', run('passes_legacy_screening'), 'stop_validation'),
        ('missing_thermal', run('thermal_description_unavailable'), 'stop_validation'),
        ('inconsistent_pass', run(changes={'internal_temperature':False}), 'stop_validation'),
        ('budget', run('continue_relaxation', {'internal_temperature':False}, elapsed_ps=195), 'stop_budget'),
        ('pass_at_budget', run(elapsed_ps=200), 'passes_screening'),
    ]
    for name, result, expected in cases:
        assert result.action == expected, (name, result)
        assert result.next_duration_ps == (10 if expected == 'continue' else 0)
        print(name + ': PASS')
    print('All controller tests passed.')

if __name__ == '__main__':
    main()
