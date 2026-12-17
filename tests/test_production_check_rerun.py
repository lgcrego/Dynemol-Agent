"""Repeated production check (dynemol_agent.thermalization.run_production_check) and its figure."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dynemol_agent import thermalization
from dynemol_agent.check_plot import plot_check
from dynemol_agent.equilibration import Criteria, block_statistics
from dynemol_agent.errors import AgentError

FIXTURE = Path(__file__).parent/'fixtures/clb_relax_internal_T'


class RerunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.th = Path(self.tmp.name)/'RUN/thermalization'
        self.stage = self.th/'stage_04_extension'
        self.stage.mkdir(parents=True)
        shutil.copy(FIXTURE/'card.inpt', self.stage/'card.inpt')
        shutil.copy(FIXTURE/'CLB.psf', self.stage/'CLB.psf')
        (self.stage/'input.prm').write_text('prm\n')
        atoms = [l for l in (FIXTURE/'input.pdb').read_text().splitlines() if l.startswith('ATOM')]
        (self.stage/'frames.pdb').write_text('t\nTITLE     t = 10.000000\n'
            'CRYST1   22.457   22.457   22.457  90.00  90.00  90.00 P 1           1\n'
            'MODEL        1\n' + '\n'.join(atoms) + '\nMASTER\nEND\n')
        (self.th/'workflow_history.json').write_text('[]\n')
        self.decision = dict(decision=dict(action='passes_screening', reason='r'), final_time_ps=60.,
                             thermalized_directory=str(self.stage), last_directory=str(self.stage),
                             forcefield_names=['input.prm', 'CLB.psf'],
                             assessment=dict(statistics={}),
                             production_check=dict(status='continue_relaxation', directory='old'))
        (self.th/'final_decision.json').write_text(json.dumps(self.decision))

    def fake_check(self, status):
        def run(runner, name, regime, offset, thermalized, updates=None, criteria=None):
            self.calls.append((name, offset, dict(updates or {})))
            return dict(status=status, failing=[], directory=str(self.th/name), card_updates=dict(updates or {}))
        self.calls = []
        return patch.object(thermalization, '_production_check', side_effect=run)

    def test_new_check_is_numbered_and_recorded(self):
        with self.fake_check('passes_screening'):
            r = thermalization.run_production_check(self.th, updates=dict(damping_Wolf=.25, cutoff_radius=None))
        self.assertEqual(self.calls, [('production_check_02', 60., {'damping_Wolf': .25})])
        self.assertEqual(r['production_check']['card_updates'], {'damping_Wolf': .25})
        self.assertEqual(r['earlier_production_checks'][0]['directory'], 'old')
        self.assertEqual(r['last_directory'], str(self.th/'production_check_02'))
        saved = json.loads((self.th/'final_decision.json').read_text())
        self.assertEqual(saved['production_check']['status'], 'passes_screening')
        (self.th/'production_check_02').mkdir()
        with self.fake_check('continue_relaxation'):
            r = thermalization.run_production_check(self.th)
        self.assertEqual(self.calls[0][0], 'production_check_03')
        self.assertEqual(r['last_directory'], str(self.stage))      # failed check: thermalized state
        self.assertEqual(len(r['earlier_production_checks']), 2)

    def test_extend_then_check(self):
        history = [dict(stage='stage_00_pilot', status='completed', directory=str(self.stage),
                        dt_fs=.2, steps=100000, start_time_ps=0.)]
        (self.th/'workflow_history.json').write_text(json.dumps(history))
        segments = []
        def segment(runner, name, regime, offset, rolling, extra_updates=None):
            segments.append((name, offset, regime.duration_ps))
            runner.previous = self.th/name
            return dict(status=self.window_status, checks={}, details={}, statistics={})
        self.window_status = 'passes_screening'
        with self.fake_check('passes_screening'), \
             patch.object(thermalization, '_seed_window'), \
             patch.object(thermalization._Runner, 'segment', segment):
            r = thermalization.run_production_check(self.th, extend_ps=20.)
        self.assertEqual(segments, [('stage_01_extension', 60., 10.), ('stage_02_extension', 70., 10.)])
        self.assertEqual(self.calls[0][:2], ('production_check_02', 80.))
        self.assertEqual(r['thermalized_directory'], str(self.th/'stage_02_extension'))
        self.assertEqual(r['extensions_after_thermalization'][0]['extend_ps'], 20.)

    def test_extend_failing_window_runs_no_check(self):
        history = [dict(stage='stage_00_pilot', status='completed', directory=str(self.stage),
                        dt_fs=.2, steps=100000, start_time_ps=0.)]
        (self.th/'workflow_history.json').write_text(json.dumps(history))
        def segment(runner, name, regime, offset, rolling, extra_updates=None):
            runner.previous = self.th/name
            return dict(status='continue_relaxation', checks={'density': False}, details={}, statistics={})
        with self.fake_check('passes_screening'), \
             patch.object(thermalization, '_seed_window'), \
             patch.object(thermalization._Runner, 'segment', segment):
            r = thermalization.run_production_check(self.th, extend_ps=10.)
        self.assertEqual(self.calls, [])
        self.assertEqual(r['decision']['action'], 'continue_relaxation')

    def test_extend_must_be_whole_extensions(self):
        with self.fake_check('passes_screening'), self.assertRaisesRegex(AgentError, 'whole number'):
            thermalization.run_production_check(self.th, extend_ps=15.)

    def test_cutoff_must_fit_the_current_box(self):
        with self.fake_check('passes_screening'), self.assertRaisesRegex(AgentError, 'half the current box'):
            thermalization.run_production_check(self.th, updates=dict(cutoff_radius=11.5))

    def test_requires_passed_thermalization(self):
        self.decision['decision']['action'] = 'stop_budget'
        (self.th/'final_decision.json').write_text(json.dumps(self.decision))
        with self.assertRaisesRegex(AgentError, 'did not pass screening'):
            thermalization.run_production_check(self.th)


class FigureTests(unittest.TestCase):
    def test_figure_is_written(self):
        rng = np.random.default_rng(1)
        t = np.arange(1000)*.01
        z = np.column_stack([300+rng.normal(0, 8, 1000), 303+rng.normal(0, 5, 1000),
                             1.08+rng.normal(0, 1e-4, 1000), .9+rng.normal(0, .3, 1000),
                             -.4+rng.normal(0, .01, 1000)])
        c = Criteria()
        c1 = type(c)(**{**c.__dict__, 'tail_fraction': 1.})
        stats = dict(temperature_com_K=block_statistics(t, z[:, 0], c1),
                     temperature_internal_K=block_statistics(t, z[:, 1], c1),
                     density_g_cm3=block_statistics(t, z[:, 2], c1),
                     pressure_atm=block_statistics(t, z[:, 3], c1),
                     potential_eV=block_statistics(t, z[:, 4]*401, c1))
        checks = dict(temperature=True, internal_temperature=False, density=True, pressure=True,
                      potential_energy=True)
        with TemporaryDirectory() as d:
            png = plot_check(Path(d)/'check.png', t, z, dict(statistics=stats, checks=checks),
                             reference=dict(statistics=stats), n_molecules=401,
                             target_temperature=300., target_pressure=1., title='test')
            self.assertGreater(png.stat().st_size, 10000)
            self.assertEqual(png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


if __name__ == '__main__':
    unittest.main()
