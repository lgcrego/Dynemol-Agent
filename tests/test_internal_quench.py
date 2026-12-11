"""Internal quench: velocity reassignment physics and orchestration; no Dynemol run."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import internal_quench as q
from tools import liquid_workflow as lw

FIXTURE = Path(__file__).parent/'fixtures/clb_quench'


def make_source(root, velocities=None):
    """A completed stage_04-like directory with a binary endpoint marker."""
    src = root/'stage_04_stabilize'
    (src/'log.trunk').mkdir(parents=True)
    (src/'sandbox.trunk').mkdir()
    for name in ('input.pdb', 'card.inpt', 'CLB.psf'):
        shutil.copy(FIXTURE/name, src/name)
    shutil.copy(FIXTURE/'thermal_metadata.dat', src/'log.trunk/thermal_metadata.dat')
    (src/'input.prm').write_text('! test\n')
    (src/'sandbox.trunk/coords.out').write_bytes(b'')
    if velocities is None:
        shutil.copy(FIXTURE/'velocity_MM.out', src/'velocity_MM.out')
    else:
        q.write_velocities(src/'velocity_MM.out', velocities)
    return src


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.top = q.read_topology(FIXTURE)
        self.v = q.read_velocities(FIXTURE/'velocity_MM.out', 1200)

    def test_topology(self):
        self.assertEqual(self.top.n_molecules, 100)
        self.assertEqual(len(self.top.masses), 1200)
        self.assertTrue(np.array_equal(np.bincount(self.top.molecule), np.full(100, 12)))

    def test_fixture_is_internally_hot(self):
        t = q.temperatures(self.v, self.top)
        self.assertAlmostEqual(t['com_K'], 302.1, delta=0.2)
        self.assertAlmostEqual(t['internal_K'], 711.7, delta=0.2)

    def test_reassignment_preserves_com_and_sets_internal(self):
        new = q.reassign(self.v, self.top, 300., np.random.default_rng(7))
        before, after = q._com_velocities(self.v, self.top)[0], q._com_velocities(new, self.top)[0]
        np.testing.assert_allclose(after, before, atol=1e-9)
        t = q.temperatures(new, self.top)
        self.assertAlmostEqual(t['internal_K'], 300., places=9)
        self.assertAlmostEqual(t['com_K'], q.temperatures(self.v, self.top)['com_K'], places=9)
        # Relative motion is redrawn, not rescaled: no memory of the hot velocities.
        rel_old = self.v - before[self.top.molecule]
        rel_new = new - after[self.top.molecule]
        self.assertLess(abs(np.corrcoef(rel_old.ravel(), rel_new.ravel())[0, 1]), 0.1)

    def test_deterministic_seed(self):
        a = q.reassign(self.v, self.top, 300., np.random.default_rng([5, 1]))
        b = q.reassign(self.v, self.top, 300., np.random.default_rng([5, 1]))
        c = q.reassign(self.v, self.top, 300., np.random.default_rng([5, 2]))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_velocity_file_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'v.inpt'
            q.write_velocities(path, self.v)
            np.testing.assert_allclose(q.read_velocities(path, 1200), self.v, rtol=1e-14, atol=1e-12)
            with self.assertRaises(ValueError):
                q.read_velocities(path, 1199)

    def test_topology_rejects_mismatch_and_rigid(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ('input.pdb', 'card.inpt', 'CLB.psf'):
                shutil.copy(FIXTURE/name, d/name)
            card = (d/'card.inpt').read_text()
            (d/'card.inpt').write_text(card.replace('species(1) % N_of_molecules = 100',
                                                    'species(1) % N_of_molecules = 99'))
            with self.assertRaises(ValueError):
                q.read_topology(d)
            (d/'card.inpt').write_text(card.replace('flex = true', 'flex = false'))
            with self.assertRaises(ValueError):
                q.read_topology(d)

    def test_apply_quench_metadata_in_sandbox(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ('input.pdb', 'card.inpt'):
                shutil.copy(FIXTURE/name, d/name)
            shutil.copy(FIXTURE/'velocity_MM.out', d/'velocity_MM.inpt')
            settings = q.QuenchSettings()
            with self.assertRaises(ValueError):      # no binary coordinate continuation
                q.apply_quench(d, self.top, settings, 1)
            (d/'sandbox.trunk').mkdir(); (d/'sandbox.trunk/coords.inpt').write_bytes(b'x')
            report = q.apply_quench(d, self.top, settings, 1)
            meta = json.loads((d/q.QUENCH_METADATA).read_text())
            self.assertEqual(meta['cycle'], 1)
            self.assertAlmostEqual(meta['temperatures_after_K']['internal_K'], 300., places=6)
            self.assertAlmostEqual(report['temperatures_before_K']['internal_K'], 711.7, delta=0.2)
            self.assertEqual((d/q.SOURCE_VELOCITIES).read_bytes(), (FIXTURE/'velocity_MM.out').read_bytes())
            self.assertLess(max(map(abs, meta['total_momentum_change_g_mol_m_s'])), 1e-6)
            with self.assertRaises(FileExistsError):  # never overwrite provenance
                q.apply_quench(d, self.top, settings, 1)


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = make_source(self.root)
        self.out = self.root/'quench'
        self.ok = SimpleNamespace(ok=True, warnings=[], errors=[])
        self.runs = []

    def prepare(self, previous, path, files, **kw):
        path.mkdir()
        for name in ('input.pdb', 'card.inpt', 'CLB.psf', 'input.prm'):
            shutil.copy(previous/name, path/name)
        shutil.copy(previous/'velocity_MM.out', path/'velocity_MM.inpt')
        (path/'sandbox.trunk').mkdir(); (path/'sandbox.trunk/coords.inpt').write_bytes(b'x')
        self.assertEqual(kw['steps'], 5000)               # 0.5 ps at 0.1 fs
        self.assertEqual(kw['duration_ps'], 0.5)
        self.assertEqual([f.parent for f in files], [previous, previous])
        return self.ok

    def fake_run(self, path, launcher):
        # Engine stand-in: output velocities = reassigned input velocities.
        self.runs.append(path)
        shutil.copy(path/'velocity_MM.inpt', path/'velocity_MM.out')

    def run_quench(self, tails, **kw):
        analyses = iter({'series': {'nuclear': {'statistics': {'temperature_internal_K': {'mean': t}}}}}
                        for t in tails)
        with patch.object(q, 'check_run', return_value=self.ok), \
             patch.object(q, 'prepare_continuation', side_effect=self.prepare), \
             patch.object(q, 'run', side_effect=self.fake_run), \
             patch.object(q, 'summarize_stage', side_effect=lambda *a, **k: next(analyses)):
            return q.run_quench(self.source, self.out, ['input.prm', 'CLB.psf'], **kw)

    def test_converges_and_chains_cycles(self):
        final = self.run_quench([505., 402., 351., 306.])
        self.assertEqual(final['status'], 'converged')
        self.assertEqual(final['cycles'], 4)
        self.assertEqual(final['quench_time_ps'], 2.)
        self.assertEqual(Path(final['last_directory']), self.out/'cycle_04')
        hist = json.loads((self.out/'workflow_history.json').read_text())
        self.assertEqual([r['status'] for r in hist], ['completed']*4)
        self.assertEqual(hist[1]['previous_directory'], str(self.out/'cycle_01'))
        self.assertEqual([r['start_time_ps'] for r in hist], [0., .5, 1., 1.5])
        for i in range(1, 5):
            meta = json.loads((self.out/f'cycle_{i:02d}'/q.QUENCH_METADATA).read_text())
            self.assertEqual(meta['rng'], [20261211, i])
        self.assertEqual(json.loads((self.out/'final.json').read_text())['status'], 'converged')

    def test_cycle_limit(self):
        final = self.run_quench([500., 450.], settings=q.QuenchSettings(max_cycles=2))
        self.assertEqual(final['status'], 'max_cycles')
        self.assertEqual(final['cycles'], 2)

    def test_not_required_when_already_equipartitioned(self):
        top = q.read_topology(FIXTURE)
        v = q.reassign(q.read_velocities(FIXTURE/'velocity_MM.out', 1200), top, 300.,
                       np.random.default_rng(3))
        shutil.rmtree(self.source); self.source = make_source(self.root, v)
        final = self.run_quench([])
        self.assertEqual(final['status'], 'not_required')
        self.assertEqual(Path(final['last_directory']), self.source)
        self.assertEqual(self.runs, [])

    def test_failed_cycle_recorded_without_final(self):
        bad = SimpleNamespace(ok=False, warnings=[], errors=['truncated run'])
        with patch.object(q, 'check_run', side_effect=[self.ok, bad]), \
             patch.object(q, 'prepare_continuation', side_effect=self.prepare), \
             patch.object(q, 'run', side_effect=self.fake_run):
            with self.assertRaises(RuntimeError):
                q.run_quench(self.source, self.out, ['input.prm', 'CLB.psf'])
        hist = json.loads((self.out/'workflow_history.json').read_text())
        self.assertEqual(hist[0]['status'], 'failed')
        self.assertFalse((self.out/'final.json').exists())

    def test_dry_run_writes_nothing(self):
        with patch.object(q, 'check_run', return_value=self.ok), \
             patch.object(q, 'prepare_continuation', side_effect=self.prepare), \
             patch.object(q, 'run') as md:
            report = q.run_quench(self.source, self.out, ['input.prm', 'CLB.psf'], dry_run=True)
        md.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertAlmostEqual(report['preview']['temperatures_after_K']['internal_K'], 300., places=6)

    def test_rejects_atomic_thermostat_source(self):
        meta = self.source/'log.trunk/thermal_metadata.dat'
        meta.write_text(meta.read_text().replace('molecular', 'atomic').replace(
            'temperature_dof = 300', 'temperature_dof = 3600'))
        with patch.object(q, 'check_run', return_value=self.ok):
            with self.assertRaises(ValueError):
                q.run_quench(self.source, self.out, ['input.prm', 'CLB.psf'])

    def test_rejects_incompatible_cycle_length(self):
        with patch.object(q, 'check_run', return_value=self.ok):
            with self.assertRaises(ValueError):   # 0.25 ps = 2,500 steps, not a multiple of frame step 1,000
                q.run_quench(self.source, self.out, ['input.prm', 'CLB.psf'],
                             settings=q.QuenchSettings(cycle_ps=.25))


class LiquidWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'relaxation').mkdir()
        (self.root/'relaxation/workflow_history.json').write_text(json.dumps(
            [dict(status='completed', simulation_validated=True)]*4))

    def test_without_quench_uses_relaxation(self):
        self.assertEqual(lw.thermalization_source(self.root), self.root/'relaxation/stage_04_stabilize')

    def test_uses_quench_endpoint(self):
        (self.root/'quench').mkdir()
        for status in ('converged', 'max_cycles', 'not_required'):
            (self.root/'quench/final.json').write_text(json.dumps(
                dict(status=status, last_directory=str(self.root/'quench/cycle_03'))))
            self.assertEqual(lw.thermalization_source(self.root), self.root/'quench/cycle_03')

    def test_incomplete_quench_blocks_thermalization(self):
        (self.root/'quench').mkdir()
        with self.assertRaises(ValueError):
            lw.thermalization_source(self.root)


if __name__ == '__main__':
    unittest.main()
