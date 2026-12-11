import unittest
from types import SimpleNamespace
from tools.workflow_reporting import decision_text, statistical_details

C = SimpleNamespace(temperature_error_K=5., temperature_drift_K=5.,
    internal_temperature_error_K=5., internal_temperature_drift_K=5.,
    pressure_error_atm=.5, density_relative_drift=.005,
    potential_drift_eV_per_molecule=.02)


def report(key, field, mean, drift, se, passed=False, **kwargs):
    a = {'checks': {key: passed}, 'statistics': {field: dict(mean=mean, drift=drift, block_se=se)},
         'thermal': {'metadata': {'active_molecules': 100}}}
    d = dict(action='continue', reason='', next_duration_ps=5., failed_checks=[key])
    return decision_text('test', 40., a, d, criteria=C, **kwargs)


class ReportingTests(unittest.TestCase):
    def test_dmso_drift(self):
        t = report('internal_temperature', 'temperature_internal_K', 301.8143307731498,
                   -6.454392723964347, 1.148626317194143)
        self.assertIn('Mean error: 1.81433 K <= 5 K  PASS', t)
        self.assertIn('Absolute drift: 6.45439 K > 5 K  FAIL', t)
        self.assertIn('2 x block SE: 2.29725 K <= 5 K  PASS', t)
    def test_molecular_uncertainty(self):
        t=report('temperature','temperature_K',300.,0.,3.)
        self.assertIn('2 x block SE: 6 K > 5 K  FAIL',t)
    def test_pressure(self):
        t=report('pressure','pressure_atm',.4,2.,.1)
        self.assertIn('Mean error: 0.6 atm > 0.5 atm  FAIL',t)
        self.assertNotIn('Absolute drift',t)
    def test_density(self):
        t=report('density','density_g_cm3',1.,.006,.001)
        self.assertIn('Relative drift: 0.006 > 0.005  FAIL',t)
    def test_energy(self):
        t=report('potential_energy','potential_eV',-117.,3.,.5)
        self.assertIn('Absolute drift: 0.03 eV/molecule > 0.02 eV/molecule  FAIL',t)
    def test_pass_is_compact(self):
        t=report('internal_temperature','temperature_internal_K',300.178,-3.728,.813,True)
        self.assertIn('300.178 K  PASS',t)
        self.assertNotIn('Absolute drift',t)
    def test_missing_stats(self):
        a={'checks':{'internal_temperature':False},'statistics':{'temperature_internal_K':{'mean':307.}}}
        d=dict(action='stop_budget',reason='',next_duration_ps=0.,failed_checks=['internal_temperature'])
        self.assertIn('Specific failed condition unavailable',decision_text('test',20,a,d,criteria=C))
    def test_custom_target(self):
        t=report('internal_temperature','temperature_internal_K',312.,0.,.5,target_temperature=320.)
        self.assertIn('Mean error: 8 K > 5 K  FAIL',t)
    def test_inconsistent_check(self):
        t=report('internal_temperature','temperature_internal_K',300.,0.,.5)
        self.assertIn('Specific failed condition unavailable',t)
    def test_incomplete_history(self):
        a={'checks':{'adequate_duration':False},'window':{'available_ps':5.,'requested_ps':20.},'status':'insufficient_duration'}
        d=dict(action='continue',reason='',next_duration_ps=15.,failed_checks=['adequate_duration'])
        t=decision_text('pilot',5,a,d)
        self.assertIn('Continue for 15 ps',t)
        self.assertNotIn('FAIL',t)

if __name__=='__main__': unittest.main()
