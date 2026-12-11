"""Regression tests for adaptive lag; no MD required."""
from tools.controller_lag import decide_adaptive, LagPolicy
from tools.controller import Policy


def main():
    checks = dict.fromkeys(('numerical','thermal_description','adequate_duration',
                            'temperature','density','pressure','potential_energy',
                            'internal_temperature'), True)
    thermal = dict(status='available', metadata=dict(thermostat_type='molecular',
                                                     atomic_dof=1800, temperature_dof=300))
    def run(label='approaching', error=30., failed=('internal_temperature',),
            status='continue_relaxation', **kwargs):
        c = checks.copy()
        c.update(dict.fromkeys(failed, False))
        args = dict(simulation_validated=True, elapsed_ps=100., density_range=(.73,.75),
                    trends={'temperature_internal_K':dict(classification=label,mean_error=error)})
        args.update(kwargs)
        return decide_adaptive(dict(status=status,checks=c,thermal=thermal), **args)
    cases = [
        ('far',run(), 'continue',20),
        ('close',run(error=8), 'continue',5),
        ('stagnating',run('stagnating'), 'continue',10),
        ('departing',run('departing'), 'continue',5),
        ('near target',run('near_target'), 'continue',10),
        ('missing history',run(trends={}), 'continue',10),
        ('multiple failures',run(failed=('density','internal_temperature')), 'continue',10),
        ('short segment recovery',run(status='insufficient_duration',failed=('adequate_duration',)), 'continue',10),
        ('budget rejects long lag',run(elapsed_ps=185), 'stop_budget',0),
        ('short lag fits budget',run(error=8,elapsed_ps=195), 'continue',5),
        ('invalid execution',run(simulation_validated=False), 'stop_validation',0),
        ('invalid density',run(density_range=(.2,.75)), 'stop_validation',0),
        ('successful screening',run(status='passes_screening',failed=()), 'passes_screening',0),
        ('failed screening',run(status='passes_screening'), 'stop_validation',0),
        ('legacy screening',run(status='passes_legacy_screening'), 'stop_validation',0),
        ('pressure far',run(failed=('pressure',),trends={'pressure_atm':dict(classification='approaching',mean_error=3.)}), 'continue',20),
        ('configurable lag',run(lag_policy=LagPolicy(long_ps=30)), 'continue',30),
        ('total budget smaller than long lag',run(elapsed_ps=0,policy=Policy(maximum_time_ps=15)), 'stop_budget',0),
    ]
    for name,result,action,duration in cases:
        assert (result.action,result.next_duration_ps)==(action,duration),(name,result)
        print(name+': PASS')
    print('All adaptive lag tests passed.')

import unittest

class LegacyLagRegression(unittest.TestCase):
    def test_legacy_cases(self):
        main()

if __name__=='__main__': unittest.main()
