"""Offline regression tests for scheduling and human-readable output."""
import unittest
from tools.controller import Policy
from tools.controller_lag import LagPolicy, decide_adaptive
from tools.workflow_reporting import decision_text
from tools.physical_controller import propose

FINE = LagPolicy(short_ps=2.5, normal_ps=5., long_ps=10.)

def choose(available, maximum=20., valid=True, density=(1.08,1.09), checks=None):
    a = dict(status='insufficient_duration', checks=dict(numerical=True, thermal_description=True, adequate_duration=False),
             window=dict(available_ps=available, requested_ps=20.))
    if checks: a['checks'].update(checks)
    d = decide_adaptive(a, simulation_validated=valid, elapsed_ps=available,
        density_range=density, trends={}, policy=Policy(continuation_ps=5.,maximum_time_ps=maximum), lag_policy=FINE)
    return a,d

class Tests(unittest.TestCase):
    def test_fine_pilot(self):
        a,d=choose(5.)
        self.assertEqual((d.action,d.next_duration_ps),('continue',15.))
        text=decision_text('fine pilot',5.,a,d)
        self.assertIn('5/20 ps (collecting)',text)
        self.assertIn('Continue for 15 ps',text)
        self.assertNotIn('adequate_duration',text)
        self.assertNotIn('next_duration_ps',text)
        self.assertNotIn('FAIL',text)
    def test_partial_history(self):
        for t,missing in [(10.,10.),(15.,5.),(17.5,2.5),(5.00000000001,15.)]:
            self.assertEqual(choose(t)[1].next_duration_ps,missing)
    def test_budget(self):
        a,d=choose(5.,maximum=15.)
        self.assertEqual((d.action,d.next_duration_ps),('stop_budget',0.))
        self.assertIn('Statistical assessment not yet possible',decision_text('pilot',5.,a,d))
    def test_numerical_validation_authority(self):
        for args in [dict(valid=False),dict(density=(.2,1.1)),dict(checks={'numerical':False}),dict(checks={'thermal_description':False})]:
            self.assertEqual(choose(5.,**args)[1].action,'stop_validation')
    def test_full_window_unchanged(self):
        a=dict(status='continue_relaxation',checks=dict(numerical=True,thermal_description=True,adequate_duration=True,internal_temperature=False),
               window=dict(available_ps=20.,requested_ps=20.),statistics={'temperature_internal_K':{'mean':307.684}})
        d=decide_adaptive(a,simulation_validated=True,elapsed_ps=20.,density_range=(1.08,1.09),
                         trends={'temperature_internal_K':{'classification':'stagnating'}},policy=Policy(continuation_ps=5.,maximum_time_ps=20.),lag_policy=FINE)
        self.assertEqual(d.action,'stop_budget')
        t=decision_text('fine',20.,a,d)
        self.assertIn('307.684 K  NOT CONVERGED',t)
        self.assertNotIn('0.0',t)
    def test_bad_window(self):
        with self.assertRaises(ValueError): choose(21.,maximum=40.)

if __name__=='__main__': unittest.main()
