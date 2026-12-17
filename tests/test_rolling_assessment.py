"""Rolling screening regressions (trailing window across continuation segments)."""
import unittest
import numpy as np
from dynemol_agent.equilibration import RollingAssessment


def synthetic():
    meta = dict(thermostat_algorithm='Berendsen', thermostat_type='molecular',
                temperature_dof=300, atomic_dof=1800, active_atoms=600,
                active_molecules=100)
    stage = dict(status='insufficient_duration', checks=dict(numerical=True,
                 thermal_description=True, adequate_duration=False),
                 thermal=dict(status='available', metadata=meta, total_atoms=600), warnings=[])
    t = 81.01 + np.arange(1, 1501)*.02
    z = np.tile([300., 300., .74, 1., -.56], (len(t), 1))
    rolling = RollingAssessment(20.)
    for i in range(0,1000,250):
        a = rolling.append(t[i:i+250],z[i:i+250],stage)
        assert a['status'] == ('passes_screening' if i==750 else 'insufficient_duration')
    assert a['window']['samples']==1000
    assert abs(a['statistics']['temperature_internal_K']['block_ps']-4)<1e-9
    print('four 5 ps segments form a valid 20 ps window: PASS')
    direct = RollingAssessment(20.).append(t[:1000],z[:1000],stage)
    assert a == direct
    print('segmented and continuous assessment equivalence: PASS')
    z[1000:,1]=330.
    a=rolling.append(t[1000:],z[1000:],stage)
    assert a['status']=='continue_relaxation' and not a['checks']['internal_temperature']
    assert a['window']['samples']==1000
    assert abs(a['statistics']['temperature_internal_K']['mean']-315)<1e-9
    print('old observations discarded; hot internal subsystem fails: PASS')
    bad=dict(stage, checks=dict(numerical=False,thermal_description=True))
    for tt, zz, aa in [(t[-250:]+5,z[-250:],bad),
                        (t[-250:]+10,z[-250:],stage),
                        (t[-250:],z[-250:],stage),
                        (t[-250:]+5,z[-250:],dict(stage, thermal=dict(stage['thermal'], metadata=dict(meta,active_atoms=601))))]:
        before=rolling.time.copy()
        try: rolling.append(tt,zz,aa)
        except ValueError: pass
        else: raise AssertionError('Invalid segment accepted')
        np.testing.assert_array_equal(before,rolling.time)
    print('failed validation, gaps, overlap and incompatible metadata rejected: PASS')



class RollingAssessmentTests(unittest.TestCase):
    def test_synthetic_segments(self):
        synthetic()

    def test_atomic_thermostat(self):
        """Atomic thermostat (e.g. dissociative water): accepted; no internal-temperature test."""
        meta = dict(thermostat_algorithm='Berendsen', thermostat_type='atomic',
                    temperature_dof=3600, atomic_dof=3600, active_atoms=1200, active_molecules=400)
        stage = dict(status='continue_relaxation', checks=dict(numerical=True, thermal_description=True),
                     thermal=dict(status='available', metadata=meta, total_atoms=1200), warnings=[])
        t = np.arange(1, 1001)*.02
        z = np.tile([300., 300., 1., 1., -.56], (len(t), 1))
        a = RollingAssessment(20.).append(t, z, stage)
        self.assertEqual(a['status'], 'passes_screening')
        self.assertNotIn('internal_temperature', a['checks'])
        bad = dict(stage, thermal=dict(stage['thermal'], metadata=dict(meta, temperature_dof=1200)))
        with self.assertRaisesRegex(ValueError, 'thermal metadata'):
            RollingAssessment(20.).append(t, z, bad)


if __name__ == '__main__':
    unittest.main()
