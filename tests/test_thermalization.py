"""dynemol_agent.thermalization: pilot, extensions, budget and production check (engine mocked)."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dynemol_agent import thermalization as th

FIXTURE = Path(__file__).parent/'fixtures/clb_relax_internal_T'
META = dict(thermostat_algorithm='Berendsen', thermostat_type='molecular', temperature_dof=300,
            atomic_dof=3600, active_atoms=1200, active_molecules=100)
STAGE = dict(status='insufficient_duration', checks=dict(numerical=True, thermal_description=True),
             thermal=dict(status='available', metadata=META, total_atoms=1200), warnings=[])


def series(n, t_int, start=None):
    """n samples; internal temperature constant, or linear from `start` to `t_int`."""
    z = np.tile([300., t_int, 1.11, 1., -.16], (n, 1))
    if start is not None:
        z[:, 1] = np.linspace(start, t_int, n)
    return z


class ThermalizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.source = root/'relax_internal_T/cycle_05'
        (self.source/'sandbox.trunk').mkdir(parents=True)
        (self.source/'sandbox.trunk/coords.out').write_bytes(b'x')
        shutil.copy(FIXTURE/'card.inpt', self.source/'card.inpt')
        for name in ('input.prm', 'CLB.psf'):
            (self.source/name).write_text('x')
        self.out = root/'thermalization'
        self.prepared = []
        self.profile = {}          # stage name -> internal-temperature profile

    def prepare(self, previous, path, ff, *, duration_ps, steps, updates, system_kind):
        path.mkdir()
        (path/'card.inpt').write_text('card')
        self.prepared.append((path.name, previous.name, duration_ps, steps, updates))
        return SimpleNamespace(ok=True, warnings=[], errors=[])

    def observations(self, path, dt_fs, offset, n_molecules):
        duration = 20. if path.name.endswith('pilot') else 10.
        log = next((u.get('mm_log_step', 100) for name, *_, u in self.prepared if name == path.name), 100)
        n = round(duration/(dt_fs*log/1000))           # one sample per log stride
        t = offset + np.arange(1, n+1)*dt_fs*log/1000
        return t, self.profile.get(path.name, lambda n: series(n, 300.))(n)

    def go(self, settings=th.Settings(), **kw):
        ok = SimpleNamespace(ok=True, warnings=[], errors=[])
        with patch.object(th, 'check_run', return_value=ok), \
             patch.object(th, 'requires_coordinate_restart', return_value=True), \
             patch.object(th, 'prepare_continuation', side_effect=self.prepare), \
             patch.object(th, 'run'), \
             patch.object(th, 'assess_run', return_value=STAGE), \
             patch.object(th, 'summarize_stage', return_value={}), \
             patch.object(th, 'observations', side_effect=self.observations):
            return th.run_thermalization(self.source, self.out, ['input.prm', 'CLB.psf'],
                                         settings=settings, **kw)

    def test_resume_reuses_finished_segments(self):
        """An analysis failure after the pilot MD: rerunning reuses the pilot, runs nothing twice."""
        real_append = th.RollingAssessment.append
        calls = dict(n=0)

        def failing_append(obj, *a, **k):
            calls['n'] += 1
            if calls['n'] == 1:
                raise ValueError('simulated analysis failure')
            return real_append(obj, *a, **k)

        with patch.object(th.RollingAssessment, 'append', failing_append), self.assertRaises(ValueError):
            self.go()
        self.assertTrue((self.out/'stage_00_pilot').is_dir())
        self.assertFalse((self.out/'final_decision.json').exists())
        self.prepared.clear()
        r = self.go()
        self.assertEqual(r['decision']['action'], 'passes_screening')
        self.assertEqual([p[0] for p in self.prepared], ['production_check'])   # pilot not prepared again
        hist = json.loads((self.out/'workflow_history.json').read_text())
        self.assertTrue(any(h.get('reused') for h in hist if h['stage'] == 'stage_00_pilot'))

    def test_resume_refuses_other_settings(self):
        from dynemol_agent.errors import AgentError
        with patch.object(th.RollingAssessment, 'append', side_effect=ValueError('x')), \
                self.assertRaises(ValueError):
            self.go()
        from dataclasses import replace
        with self.assertRaisesRegex(AgentError, 'other settings'):
            self.go(replace(th.Settings(), maximum_ps=60.))

    def test_pilot_passes_then_production_check(self):
        r = self.go()
        self.assertEqual(r['decision']['action'], 'passes_screening')
        self.assertEqual(r['final_time_ps'], 20.)
        self.assertEqual(r['production_check']['status'], 'passes_screening')
        self.assertEqual(Path(r['last_directory']).name, 'production_check')
        self.assertEqual(Path(r['thermalized_directory']).name, 'stage_00_pilot')
        (pilot, src, d1, s1, u1), (check, prev, d2, s2, u2) = self.prepared
        self.assertEqual((pilot, src, d1, s1), ('stage_00_pilot', 'cycle_05', 20., 100000))
        self.assertEqual((u1['thermal_relaxation_time'], u1['pressure_relaxation_time']), (.1, .05))
        self.assertEqual((check, prev, d2, s2), ('production_check', 'stage_00_pilot', 10., 50000))
        self.assertEqual((u2['thermal_relaxation_time'], u2['pressure_relaxation_time']), (.1, .1))
        hist = json.loads((self.out/'workflow_history.json').read_text())
        self.assertEqual([h['status'] for h in hist], ['completed', 'completed'])
        self.assertEqual(json.loads((self.out/'final_decision.json').read_text())['final_time_ps'], 20.)

    def test_extension_until_window_passes(self):
        # pilot: internal T rises 285 -> 300 K (mean and drift fail); extensions flat at 300 K
        self.profile['stage_00_pilot'] = lambda n: series(n, 300., start=285.)
        r = self.go()
        self.assertEqual(r['decision']['action'], 'passes_screening')
        # pilot mean 292.5 K fails; after one extension the window mean (298.1 K) is within
        # 5 K; the internal temperature has no drift test
        self.assertEqual(r['final_time_ps'], 30.)
        self.assertEqual([p[0] for p in self.prepared],
                         ['stage_00_pilot', 'stage_01_extension', 'production_check'])
        self.assertEqual([p[1] for p in self.prepared[1:]],
                         ['stage_00_pilot', 'stage_01_extension'])

    def test_budget_exhausted_no_check(self):
        cold = lambda n: series(n, 280.)
        self.profile.update(stage_00_pilot=cold, stage_01_extension=cold, stage_02_extension=cold)
        r = self.go(th.Settings(maximum_ps=40.))
        self.assertEqual(r['decision']['action'], 'stop_budget')
        self.assertEqual(r['final_time_ps'], 40.)
        self.assertNotIn('production_check', r)
        self.assertIn('internal_temperature', r['decision']['reason'])

    def test_failed_check_keeps_thermalized_endpoint(self):
        # 20 ps at 300 K + 10 ps at 312 K: the 30 ps mean (304 K) is within 5 K, but the
        # check's own mean is beyond the 10 K guard
        self.profile['production_check'] = lambda n: series(n, 312.)
        r = self.go()
        self.assertEqual(r['production_check']['status'], 'continue_relaxation')
        self.assertIn('internal_temperature', r['production_check']['failing'])
        self.assertAlmostEqual(r['production_check']['shifts']['temperature_internal_K']['delta'], 12.)
        self.assertEqual(Path(r['last_directory']).name, 'stage_00_pilot')

    def test_check_internal_T_judged_with_the_window(self):
        # test54-like: window 300 K, check 293.5 K -> 30 ps mean 297.8 K passes
        self.profile['production_check'] = lambda n: series(n, 293.5)
        r = self.go()
        self.assertEqual(r['production_check']['status'], 'passes_screening')
        d = r['production_check']['assessment']['details']['internal_temperature']
        self.assertAlmostEqual(d['mean']['value'], (20*300. + 10*293.5)/30, places=6)
        self.assertEqual(d['mean']['span_ps'], 30.)
        self.assertTrue(d['drift']['ok'])

    def test_check_internal_T_drift_fails(self):
        # a steady 12 K fall within the check fails the drift test, though the 30 ps mean passes
        self.profile['production_check'] = lambda n: series(n, 294., start=306.)
        r = self.go()
        self.assertEqual(r['production_check']['status'], 'continue_relaxation')
        d = r['production_check']['assessment']['details']['internal_temperature']
        self.assertTrue(d['mean']['ok'])
        self.assertFalse(d['drift']['ok'])

    def test_check_disabled(self):
        r = self.go(th.Settings(run_check=False))
        self.assertNotIn('production_check', r)
        self.assertEqual([p[0] for p in self.prepared], ['stage_00_pilot'])

    def test_dry_run_creates_nothing(self):
        r = self.go(dry_run=True)
        self.assertEqual(r['status'], 'dry_run')
        self.assertFalse(self.out.exists())

    def test_forecast(self):
        a = dict(checks=dict(internal_temperature=False, temperature=True),
                 statistics=dict(temperature_internal_K=dict(mean=290., drift=4.)))
        self.assertAlmostEqual(th.forecast(a, 300., 20.)['internal_temperature'], 10/(4*5/80))
        a['statistics']['temperature_internal_K']['drift'] = -4.
        self.assertIsNone(th.forecast(a, 300., 20.)['internal_temperature'])

    def test_regime_step_validation(self):
        self.assertEqual(th.Regime(10., .1, .1, .1).steps(), 100000)
        with self.assertRaises(ValueError):
            th.Regime(10.05, .2, .1, .05).steps()      # 50,250 steps, not a multiple of 1,000


    def test_trial_extension_settings_keep_the_sampling_grid(self):
        from dynemol_agent.liquid_workflow import thermalization_settings
        self.profile['stage_00_pilot'] = lambda n: series(n, 300., start=280.)
        r = self.go(thermalization_settings(True, extension_dt=.1, extension_tau_p=.1, drift_significance=2.))
        self.assertEqual(r['decision']['action'], 'passes_screening')
        ext = [p for p in self.prepared if p[0] == 'stage_01_extension'][0]
        self.assertEqual(ext[2:4], (10., 100000))
        self.assertEqual((ext[4]['pressure_relaxation_time'], ext[4]['mm_log_step'], ext[4]['mm_frame_step']),
                         (.1, 200, 2000))
        self.assertEqual(r['settings']['criteria']['drift_significance'], 2.)


class DriftTestTests(unittest.TestCase):
    def stats(self, drift, sigma, mean=300.):
        return dict(mean=mean, block_se=.5, drift=drift, drift_sigma=sigma, block_ps=2.)

    def check(self, k, drift, sigma):
        from dynemol_agent.equilibration import Criteria, _physical_checks
        c = Criteria(drift_significance=k)
        T = self.stats(drift, sigma)
        data = dict(temperature_K=T, temperature_internal_K=self.stats(0, 1.), pressure_atm=self.stats(0, .01, 1.),
                    density_g_cm3=self.stats(0, 1e-5, 1.), potential_eV=self.stats(0, .1, -100.))
        thermal = dict(status='available', metadata=META)
        return _physical_checks(data, c, 100, 300., 1., thermal)['temperature']     # COM temperature

    def test_rule(self):
        self.assertFalse(self.check(0., 6.8, 3.8))          # fixed limit only
        self.assertTrue(self.check(2., 6.8, 3.8))           # within 2 sigma of the noise
        self.assertFalse(self.check(2., 6.8, 1.0))          # significant drift
        self.assertFalse(self.check(2., 16., 10.))          # above 3x the limit
        self.assertTrue(self.check(2., 4.0, .1))            # under the limit always passes

    def test_drift_sigma(self):
        from dynemol_agent.equilibration import Criteria, block_statistics
        rng = np.random.default_rng(3)
        t = np.arange(1000)*.01
        s = block_statistics(t, rng.normal(0, 1, 1000), Criteria(tail_fraction=1.))
        means = np.asarray(s['block_means']); x = np.arange(5.)
        res = means - np.polyval(np.polyfit(x, means, 1), x)
        self.assertAlmostEqual(s['drift_sigma'], np.sqrt((res**2).sum()/3)*4/np.sqrt(10), places=12)
        ramp = block_statistics(t, t*2., Criteria(tail_fraction=1.))     # pure trend: no noise
        self.assertLess(ramp['drift_sigma'], 1e-9)


class InternalTemperatureTests(unittest.TestCase):
    def details(self, mean, block_se, acf_se=0.):
        from dynemol_agent.equilibration import Criteria, criterion_details
        s = lambda m, se=.1: dict(mean=m, block_se=se, acf_se=0., drift=40., drift_sigma=.1, block_ps=2.)
        data = dict(temperature_K=s(300.), temperature_internal_K=dict(s(mean, block_se), acf_se=acf_se),
                    pressure_atm=s(1.), density_g_cm3=s(1.), potential_eV=s(-100.))
        return criterion_details(data, Criteria(), 100, 300., 1., dict(status='available', metadata=META))

    def test_mean_only_with_statistical_tolerance(self):
        d = self.details(304., .5)['internal_temperature']
        self.assertEqual(set(d), {'mean'})                       # no drift or precision test
        self.assertTrue(d['mean']['ok'])
        self.assertFalse(self.details(306., .5)['internal_temperature']['mean']['ok'])
        wide = self.details(306., .5, acf_se=3.5)['internal_temperature']['mean']   # 2 SE = 7 K
        self.assertAlmostEqual(wide['limit'], 7.)
        self.assertTrue(wide['ok'])
        capped = self.details(311., 8.)['internal_temperature']['mean']             # 2 SE = 16 K
        self.assertEqual(capped['limit'], 10.)
        self.assertFalse(capped['ok'])

    def test_autocorrelation_se(self):
        from dynemol_agent.equilibration import autocorrelation_se
        rng = np.random.default_rng(5)
        white = rng.normal(0, 1, 4000)
        self.assertAlmostEqual(autocorrelation_se(white), 1/np.sqrt(4000), delta=.2/np.sqrt(4000))
        slow = np.convolve(rng.normal(0, 1, 4100), np.ones(100)/10, 'valid')[:4000]   # correlated
        self.assertGreater(autocorrelation_se(slow), 3*slow.std()/np.sqrt(4000))


if __name__ == '__main__':
    unittest.main()
