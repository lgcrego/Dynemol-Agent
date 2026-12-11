"""Pure policy regression tests (no MD)."""
import unittest
from copy import deepcopy
from tools.physical_controller import propose, replay


def record(end):
    checks = dict.fromkeys(('numerical','thermal_description','adequate_duration',
                           'temperature','density','pressure','potential_energy'), True)
    checks['internal_temperature'] = False
    return dict(status='completed', simulation_validated=True, dt_fs=.2,
                start_time_ps=end-10, cumulative_time_ps=end, steps=50000,
                decision={'action':'continue'}, assessment=dict(status='continue_relaxation',
                    checks=checks, window={'available_ps':20},
                    statistics={'temperature_internal_K':{'mean':310}}),
                trends={'temperature_internal_K':{'classification':'stagnating','mean_level':310}})


class PhysicalPolicyTests(unittest.TestCase):
    def setUp(self):
        self.h = [record(t) for t in (30,40,50)]

    def test_persistence_and_budget(self):
        self.assertIsNone(propose(self.h[:2]))
        p = propose(self.h)
        self.assertEqual((p['switch_time_ps'],p['standard_steps'],p['fine_budget_ps']), (50,250000,35))
        self.assertIsNone(propose(self.h, maximum_steps=400000))

    def test_cooling_resets_streak(self):
        self.h[1]['trends']['temperature_internal_K']['classification']='approaching'
        self.assertIsNone(propose(self.h))

    def test_other_failure_blocks_intervention(self):
        for key in ('numerical','thermal_description','adequate_duration','pressure'):
            h=deepcopy(self.h); h[-1]['assessment']['checks'][key]=False
            self.assertIsNone(propose(h))

    def test_no_switch_after_screening_or_in_fine_regime(self):
        for action in ('passes_screening','stop_budget','stop_validation'):
            h=deepcopy(self.h); h[-1]['decision']['action']=action
            self.assertIsNone(propose(h))
        self.h[-1]['dt_fs']=.1
        self.assertIsNone(propose(self.h))

    def test_no_lookahead(self):
        h=self.h+[record(60)]
        self.assertEqual(replay(h)['switch_time_ps'],50)

    def test_undercooling_or_near_target(self):
        self.h[-1]['assessment']['statistics']['temperature_internal_K']['mean']=290
        self.assertIsNone(propose(self.h))

    def test_symmetric_underheating(self):
        for r in self.h:
            r['assessment']['statistics']['temperature_internal_K']['mean']=290
            r['trends']['temperature_internal_K']['mean_level']=290
        self.assertEqual(propose(self.h)['imbalance'], 'underheating')

    def test_progress_prevents_switch_both_directions(self):
        for sign in (-1,1):
            for r,err in zip(self.h,(20,16,12)):
                val=300+sign*err
                r['assessment']['statistics']['temperature_internal_K']['mean']=val
                r['trends']['temperature_internal_K']['mean_level']=val
            self.assertIsNone(propose(self.h))

    def test_side_change_resets_streak(self):
        r=self.h[1]
        r['assessment']['statistics']['temperature_internal_K']['mean']=290
        r['trends']['temperature_internal_K']['mean_level']=290
        self.assertIsNone(propose(self.h))

    def test_recent_window_not_entire_streak(self):
        for r, val in zip(self.h,(330,320,310)):
            r['assessment']['statistics']['temperature_internal_K']['mean']=val
            r['trends']['temperature_internal_K']['mean_level']=val
        self.h.extend([record(60),record(70)])
        self.assertEqual(replay(self.h)['switch_time_ps'],70)

if __name__=='__main__':
    unittest.main()
