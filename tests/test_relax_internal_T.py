"""Internal-T relaxation: velocity reassignment physics and orchestration; no Dynemol run."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dynemol_agent import relax_internal_T as q
from dynemol_agent import liquid_workflow as lw

FIXTURE = Path(__file__).parent/'fixtures/clb_relax_internal_T'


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
        self.assertTrue(np.array_equal(np.bincount(self.top.group), np.full(100, 12)))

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
        rel_old = self.v - before[self.top.group]
        rel_new = new - after[self.top.group]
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

    def test_apply_internal_reset_metadata_in_sandbox(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ('input.pdb', 'card.inpt'):
                shutil.copy(FIXTURE/name, d/name)
            shutil.copy(FIXTURE/'velocity_MM.out', d/'velocity_MM.inpt')
            settings = q.InternalTSettings()
            with self.assertRaises(ValueError):      # no binary coordinate continuation
                q.apply_internal_reset(d, self.top, settings, 1)
            (d/'sandbox.trunk').mkdir(); (d/'sandbox.trunk/coords.inpt').write_bytes(b'x')
            report = q.apply_internal_reset(d, self.top, settings, 1)
            meta = json.loads((d/q.RESET_METADATA).read_text())
            self.assertEqual(meta['cycle'], 1)
            self.assertAlmostEqual(meta['temperatures_after_K']['internal_K'], 300., places=6)
            self.assertAlmostEqual(report['temperatures_before_K']['internal_K'], 711.7, delta=0.2)
            self.assertEqual((d/q.SOURCE_VELOCITIES).read_bytes(), (FIXTURE/'velocity_MM.out').read_bytes())
            self.assertLess(max(map(abs, meta['total_momentum_change_g_mol_m_s'])), 1e-6)
            with self.assertRaises(FileExistsError):  # never overwrite provenance
                q.apply_internal_reset(d, self.top, settings, 1)


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = make_source(self.root)
        self.out = self.root/'relax_internal_T'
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

    def run_relax_internal_T(self, tails, **kw):
        analyses = iter({'series': {'nuclear': {'statistics': {'temperature_internal_K': {'mean': t}}}}}
                        for t in tails)
        with patch.object(q, 'check_run', return_value=self.ok), \
             patch.object(q, 'prepare_continuation', side_effect=self.prepare), \
             patch.object(q, 'run', side_effect=self.fake_run), \
             patch.object(q, 'summarize_stage', side_effect=lambda *a, **k: next(analyses)):
            return q.run_relax_internal_T(self.source, self.out, ['input.prm', 'CLB.psf'], **kw)

    def test_converges_and_chains_cycles(self):
        final = self.run_relax_internal_T([505., 402., 351., 302.])
        self.assertEqual(final['status'], 'converged')
        self.assertEqual(final['cycles'], 4)
        self.assertEqual(final['relax_internal_T_ps'], 2.)
        self.assertEqual(Path(final['last_directory']), self.out/'cycle_04')
        hist = json.loads((self.out/'workflow_history.json').read_text())
        self.assertEqual([r['status'] for r in hist], ['completed']*4)
        self.assertEqual(hist[1]['previous_directory'], str(self.out/'cycle_01'))
        self.assertEqual([r['start_time_ps'] for r in hist], [0., .5, 1., 1.5])
        for i in range(1, 5):
            meta = json.loads((self.out/f'cycle_{i:02d}'/q.RESET_METADATA).read_text())
            self.assertEqual(meta['rng'], [20261211, i])
        self.assertEqual(json.loads((self.out/'final.json').read_text())['status'], 'converged')

    def test_cycle_limit(self):
        final = self.run_relax_internal_T([500., 450.], settings=q.InternalTSettings(max_cycles=2))
        self.assertEqual(final['status'], 'max_cycles')
        self.assertEqual(final['cycles'], 2)

    def test_not_required_when_already_equipartitioned(self):
        top = q.read_topology(FIXTURE)
        v = q.reassign(q.read_velocities(FIXTURE/'velocity_MM.out', 1200), top, 300.,
                       np.random.default_rng(3))
        shutil.rmtree(self.source); self.source = make_source(self.root, v)
        final = self.run_relax_internal_T([])
        self.assertEqual(final['status'], 'not_required')
        self.assertEqual(Path(final['last_directory']), self.source)
        self.assertEqual(self.runs, [])

    def test_failed_cycle_recorded_without_final(self):
        bad = SimpleNamespace(ok=False, warnings=[], errors=['truncated run'])
        with patch.object(q, 'check_run', side_effect=[self.ok, bad]), \
             patch.object(q, 'prepare_continuation', side_effect=self.prepare), \
             patch.object(q, 'run', side_effect=self.fake_run):
            with self.assertRaises(RuntimeError):
                q.run_relax_internal_T(self.source, self.out, ['input.prm', 'CLB.psf'])
        hist = json.loads((self.out/'workflow_history.json').read_text())
        self.assertEqual(hist[0]['status'], 'failed')
        self.assertFalse((self.out/'final.json').exists())

    def test_dry_run_writes_nothing(self):
        with patch.object(q, 'check_run', return_value=self.ok), \
             patch.object(q, 'prepare_continuation', side_effect=self.prepare), \
             patch.object(q, 'run') as md:
            report = q.run_relax_internal_T(self.source, self.out, ['input.prm', 'CLB.psf'], dry_run=True)
        md.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertAlmostEqual(report['preview']['temperatures_after_K']['internal_K'], 300., places=6)

    def test_atomic_thermostat_source_is_not_required(self):
        meta = self.source/'log.trunk/thermal_metadata.dat'
        meta.write_text(meta.read_text().replace('molecular', 'atomic').replace(
            'temperature_dof = 300', 'temperature_dof = 3600'))
        with patch.object(q, 'check_run', return_value=self.ok), patch.object(q, 'run') as md:
            final = q.run_relax_internal_T(self.source, self.out, ['input.prm', 'CLB.psf'])
        md.assert_not_called()
        self.assertEqual((final['status'], final['cycles'], final['last_directory']),
                         ('not_required', 0, str(self.source)))
        self.assertEqual(json.loads((self.out/'final.json').read_text())['status'], 'not_required')

    def test_rejects_incompatible_cycle_length(self):
        with patch.object(q, 'check_run', return_value=self.ok):
            with self.assertRaises(ValueError):   # 0.25 ps = 2,500 steps, not a multiple of frame step 1,000
                q.run_relax_internal_T(self.source, self.out, ['input.prm', 'CLB.psf'],
                             settings=q.InternalTSettings(cycle_ps=.25))


class LiquidWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'relaxation').mkdir()
        (self.root/'relaxation/workflow_history.json').write_text(json.dumps(
            [dict(status='completed', simulation_validated=True)]*4))

    def test_without_relax_internal_T_uses_relaxation(self):
        self.assertEqual(lw.thermalization_source(self.root), self.root/'relaxation/stage_04_stabilize')

    def test_uses_relax_internal_T_endpoint(self):
        (self.root/'relax_internal_T').mkdir()
        for status in ('converged', 'max_cycles', 'not_required'):
            (self.root/'relax_internal_T/final.json').write_text(json.dumps(
                dict(status=status, last_directory=str(self.root/'relax_internal_T/cycle_03'))))
            self.assertEqual(lw.thermalization_source(self.root), self.root/'relax_internal_T/cycle_03')

    def test_incomplete_relax_internal_T_blocks_thermalization(self):
        (self.root/'relax_internal_T').mkdir()
        with self.assertRaises(ValueError):
            lw.thermalization_source(self.root)


if __name__ == '__main__':
    unittest.main()


class WarmStartTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'forcefield').mkdir()
        for name in ('input.pdb', 'card.inpt'):
            shutil.copy(FIXTURE/name, self.root/name)
        shutil.copy(FIXTURE/'CLB.psf', self.root/'forcefield/CLB.psf')

    def test_both_temperatures_exact_and_no_drift(self):
        top = q.read_topology(self.root, self.root/'forcefield')
        v = q.warm_start(top, 300., np.random.default_rng(1))
        kg = top.masses*q.IMOL
        vcm, M = q._com_velocities(v, top)
        e_com = 0.5*np.sum(M[:, None]*vcm*vcm)
        self.assertAlmostEqual(2*e_com/((3*100-3)*q.BOLTZ), 300., places=8)
        self.assertAlmostEqual(q.temperatures(v, top)['internal_K'], 300., places=8)
        np.testing.assert_allclose((kg[:, None]*v).sum(axis=0), 0., atol=1e-30)

    def test_write_warm_start_files_and_determinism(self):
        path, report = q.write_warm_start(self.root, self.root/'ws', 300., 7)
        self.assertEqual(path, self.root/'ws/velocity_MM.inpt')
        self.assertEqual(json.loads((self.root/'ws/warm_start.json').read_text())['seed'], 7)
        self.assertAlmostEqual(report['temperatures_K']['internal_K'], 300., places=6)
        _, again = q.write_warm_start(self.root, self.root/'ws2', 300., 7)
        self.assertEqual(report['sha256'], again['sha256'])
        with self.assertRaises(FileExistsError):
            q.write_warm_start(self.root, self.root/'ws', 300., 7)


class RelaxWarmStartWiring(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'forcefield').mkdir()
        for name in ('input.pdb', 'card.inpt'):
            shutil.copy(FIXTURE/name, self.root/name)
        shutil.copy(FIXTURE/'CLB.psf', self.root/'forcefield/CLB.psf')
        self.manifest = dict(residue='CLB', temperature_K=300.)

    def call(self, **kw):
        from dynemol_agent import workflow
        with patch.object(lw, 'load_preparation', return_value=self.manifest), \
             patch.object(workflow, 'run_workflow') as rw:
            lw.relax(self.root, 'launcher', **kw)
        return rw.call_args.kwargs

    def test_default_passes_warm_start_velocities(self):
        kw = self.call()
        self.assertEqual(kw['initial_velocities'], self.root/'warm_start/velocity_MM.inpt')
        kw = self.call()                                 # rerun reuses the recorded file
        self.assertEqual(kw['initial_velocities'], self.root/'warm_start/velocity_MM.inpt')

    def test_tampered_warm_start_rejected(self):
        self.call()
        (self.root/'warm_start/velocity_MM.inpt').write_text('0 0 0\n')
        with self.assertRaises(ValueError):
            self.call()

    def test_disabled(self):
        self.assertIsNone(self.call(warm_start=False)['initial_velocities'])
        self.assertFalse((self.root/'warm_start').exists())

    def test_run_workflow_sets_read_velocities(self):
        from dynemol_agent import workflow
        from dynemol_agent.workflow import Stage
        seen = {}
        def fake_prepare(**kw):
            seen.update(kw); raise RuntimeError('stop after preparation')
        with patch.object(workflow, 'prepare_run', side_effect=fake_prepare):
            with self.assertRaises(RuntimeError):
                workflow.run_workflow(self.root/'relaxation', self.root/'input.pdb', [], self.root/'card.inpt',
                                      [Stage('s1', .01, 1000, {})], initial_velocities=self.root/'v.inpt')
        self.assertEqual(seen['velocities'], self.root/'v.inpt')
        self.assertTrue(seen['updates']['read_velocities'])
