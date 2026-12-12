"""tools.thermalization: pilot, extensions, budget and production check (engine mocked)."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import thermalization as th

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
        n = round(duration/(dt_fs*100/1000))           # one sample per 100 steps
        t = offset + np.arange(1, n+1)*dt_fs*100/1000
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
        self.assertEqual((check, prev, d2, s2), ('production_check', 'stage_00_pilot', 10., 100000))
        self.assertEqual((u2['thermal_relaxation_time'], u2['pressure_relaxation_time']), (.1, .1))
        hist = json.loads((self.out/'workflow_history.json').read_text())
        self.assertEqual([h['status'] for h in hist], ['completed', 'completed'])
        self.assertEqual(json.loads((self.out/'final_decision.json').read_text())['final_time_ps'], 20.)

    def test_extension_until_window_passes(self):
        # pilot: internal T rises 285 -> 300 K (mean and drift fail); extensions flat at 300 K
        self.profile['stage_00_pilot'] = lambda n: series(n, 300., start=285.)
        r = self.go()
        self.assertEqual(r['decision']['action'], 'passes_screening')
        # after one extension the 20 ps window still holds the pilot's rising second half
        # (drift 6 K > 5 K); the second extension clears it
        self.assertEqual(r['final_time_ps'], 40.)
        self.assertEqual([p[0] for p in self.prepared],
                         ['stage_00_pilot', 'stage_01_extension', 'stage_02_extension', 'production_check'])
        self.assertEqual([p[1] for p in self.prepared[1:]],
                         ['stage_00_pilot', 'stage_01_extension', 'stage_02_extension'])

    def test_budget_exhausted_no_check(self):
        cold = lambda n: series(n, 280.)
        self.profile.update(stage_00_pilot=cold, stage_01_extension=cold, stage_02_extension=cold)
        r = self.go(th.Settings(maximum_ps=40.))
        self.assertEqual(r['decision']['action'], 'stop_budget')
        self.assertEqual(r['final_time_ps'], 40.)
        self.assertNotIn('production_check', r)
        self.assertIn('internal_temperature', r['decision']['reason'])

    def test_failed_check_keeps_thermalized_endpoint(self):
        self.profile['production_check'] = lambda n: series(n, 310.)
        r = self.go()
        self.assertEqual(r['production_check']['status'], 'continue_relaxation')
        self.assertIn('internal_temperature', r['production_check']['failing'])
        self.assertAlmostEqual(r['production_check']['shifts']['temperature_internal_K']['delta'], 10.)
        self.assertEqual(Path(r['last_directory']).name, 'stage_00_pilot')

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


if __name__ == '__main__':
    unittest.main()
