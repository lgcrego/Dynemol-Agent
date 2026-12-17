"""liquid_workflow run-all: phase order, resume and stop behaviour (phases mocked)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dynemol_agent import liquid_workflow as lw


class RunAllTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'run'
        self.launcher = Path(self.tmp.name)/'launcher.sh'
        self.launcher.write_text('#!/bin/bash\n')
        self.calls = []
        self.kwargs = dict(smiles='Clc1ccccc1', residue='CLB', count=100, density=1.098,
                           temperature=300., pressure=1., tolerance=2., seed=12345,
                           expected_formula=None, frcmods=[])
        self.manifest = dict(residue='CLB', count=100, reference_density_g_cm3=1.098,
                             canonical_smiles='Clc1ccccc1',
                             temperature_K=300.)

    # fake phases create the markers that _phase_state looks for
    def prepare(self, output, **kw):
        self.calls.append('prepare'); output.mkdir(parents=True)
        (output/'preparation.json').write_text(json.dumps(self.manifest))

    def relax(self, root, launcher, **kw):
        self.calls.append('relax'); (root/'relaxation').mkdir()
        (root/'relaxation/workflow_history.json').write_text(json.dumps(
            [dict(stage=f's{i}', status='completed', simulation_validated=True, duration_ps=d)
             for i, d in enumerate((.01, 1., 10., 5.))]))

    def internal(self, root, launcher, dry_run, settings):
        self.calls.append('relax-internal-T'); (root/'relax_internal_T').mkdir()
        (root/'relax_internal_T/final.json').write_text(json.dumps(
            dict(status='converged', cycles=7, relax_internal_T_ps=3.5,
                 last_directory=str(root/'relax_internal_T/cycle_07'))))

    def thermalize(self, root, launcher, dry_run, production_check=True, settings=None):
        self.calls.append('thermalize'); (root/'thermalization').mkdir()
        result = dict(final_time_ps=20., decision=dict(action='passes_screening', reason='ok'),
                      settings=dict(check=dict(duration_ps=10.)))
        if production_check:
            result['production_check'] = dict(status='passes_screening', failing=[])
        (root/'thermalization/final_decision.json').write_text(json.dumps(result))

    def run_pipeline(self, **kw):
        with patch.object(lw, 'prepare', side_effect=self.prepare), \
             patch.object(lw, 'relax', side_effect=self.relax), \
             patch.object(lw, 'relax_internal_t', side_effect=self.internal), \
             patch.object(lw, 'thermalize', side_effect=self.thermalize), \
             patch.object(lw, 'load_preparation', side_effect=lambda r: self.manifest), \
             patch('dynemol_agent.smiles_to_pdb.canonical_smiles', side_effect=lambda smi: smi):
            return lw.run_all(self.root, **{'launcher': self.launcher, **kw})

    def test_missing_launcher_fails_before_any_work(self):
        from dynemol_agent.errors import AgentError
        with patch.dict('os.environ', {}, clear=True), self.assertRaisesRegex(AgentError, 'launcher'):
            self.run_pipeline(prepare_kwargs=self.kwargs, launcher=None)
        self.assertEqual(self.calls, [])
        with patch.dict('os.environ', {'DYNEMOL_AGENT_LAUNCHER': str(self.launcher)}):
            self.run_pipeline(prepare_kwargs=self.kwargs, launcher=None, stop_after='relax')
        self.assertEqual(self.calls, ['prepare', 'relax'])

    def test_resume_refuses_another_molecule(self):
        self.run_pipeline(prepare_kwargs=self.kwargs, stop_after='prepare')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.run_pipeline(prepare_kwargs=dict(self.kwargs, smiles='Brc1ccccc1'))

    def test_full_sequence_and_summary(self):
        s = self.run_pipeline(prepare_kwargs=self.kwargs)
        self.assertEqual(self.calls, list(lw.PHASES))
        self.assertAlmostEqual(s['total_md_ps'], 16.01 + 3.5 + 20. + 10.)
        self.assertEqual(s['production_check'], 'passes_screening')
        self.assertEqual(s['thermalization_action'], 'passes_screening')
        log = json.loads((self.root/'pipeline.json').read_text())
        self.assertEqual([e['phase'] for e in log], list(lw.PHASES))
        self.assertTrue(all(e['status'] == 'completed' for e in log))

    def test_rerun_resumes_and_skips_finished(self):
        self.run_pipeline(prepare_kwargs=self.kwargs, stop_after='relax')
        self.assertEqual(self.calls, ['prepare', 'relax'])
        self.calls.clear()
        self.run_pipeline()                                  # no preparation arguments needed now
        self.assertEqual(self.calls, ['relax-internal-T', 'thermalize'])
        self.calls.clear()
        self.run_pipeline()
        self.assertEqual(self.calls, [])

    def test_skip_internal_T(self):
        self.run_pipeline(prepare_kwargs=self.kwargs, skip_internal_T=True)
        self.assertEqual(self.calls, ['prepare', 'relax', 'thermalize'])

    def test_failure_is_recorded_and_stops(self):
        def boom(root, launcher, **kw):
            self.calls.append('relax'); (root/'relaxation').mkdir()
            raise RuntimeError('launcher failed')
        self.relax = boom
        with self.assertRaises(RuntimeError):
            self.run_pipeline(prepare_kwargs=self.kwargs)
        self.assertEqual(self.calls, ['prepare', 'relax'])
        log = json.loads((self.root/'pipeline.json').read_text())
        self.assertEqual((log[-1]['phase'], log[-1]['status']), ('relax', 'failed'))
        with self.assertRaises(ValueError):         # unfinished relaxation blocks a rerun
            self.run_pipeline()

    def test_unfinished_internal_T_blocks(self):
        self.run_pipeline(prepare_kwargs=self.kwargs, stop_after='relax')
        (self.root/'relax_internal_T').mkdir()
        with self.assertRaises(ValueError):
            self.run_pipeline()

    def test_mismatched_preparation_arguments(self):
        self.run_pipeline(prepare_kwargs=self.kwargs, stop_after='prepare')
        with self.assertRaises(ValueError):
            self.run_pipeline(prepare_kwargs=dict(self.kwargs, count=200))

    def test_missing_preparation_arguments(self):
        with self.assertRaises(ValueError):
            self.run_pipeline()

    def test_existing_unprepared_directory(self):
        self.root.mkdir()
        with self.assertRaises(ValueError):
            self.run_pipeline(prepare_kwargs=self.kwargs)


if __name__ == '__main__':
    unittest.main()
