"""Orchestration tests; no Dynemol execution or real trajectory required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from tools import pilot_workflow as p


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'inputs'; self.source.mkdir()
        self.output = self.root/'test31'
        self.launcher = self.root/'launcher.sh'; self.launcher.touch()
        (self.source/'card.inpt').write_text('''DRIVER = MM_Dynamics
file_type = structure
file_format = pdb
t_i = 0.d0
t_f = 50
n_t = 250000
thermostat = Berendsen
temperature = 300.d0
pressure = 1.d0
MM_log_step = 100
MM_frame_step = 1000
read_velocities = true
''')
        for name in ('input.pdb','velocity_MM.inpt','input.prm','ACN.psf'):
            (self.source/name).touch()
        self.ok = SimpleNamespace(ok=True, warnings=[], errors=[])
        self.kw = dict(forcefield_names=('input.prm','ACN.psf'), launcher=self.launcher)

    def prepare(self, path, *args, **kw):
        path.mkdir(parents=True)
        (path/'card.inpt').write_text((self.source/'card.inpt').read_text())
        return self.ok

    def test_dry_run(self):
        with patch.object(p,'prepare_run',side_effect=self.prepare) as prep, \
             patch.object(p,'run') as md, patch.object(p,'run_adaptive') as adaptive:
            report = p.run_pilot(self.source,self.output,dry_run=True,**self.kw)
            self.assertEqual(report['pilot_steps'],100000)
            self.assertEqual(prep.call_args.kwargs['updates']['n_t'],100000)
            self.assertFalse(self.output.exists())
            md.assert_not_called(); adaptive.assert_not_called()

    def test_success_and_budget(self):
        def adaptive(source, output, **kw):
            record = json.loads((source/'workflow_history.json').read_text())[0]
            self.assertEqual(record['status'],'completed')
            self.assertEqual(record['start_time_ps'],0.)
            self.assertEqual(record['cumulative_time_ps'],20.)
            self.assertEqual(kw['maximum_time_ps'],120.)
            self.assertEqual(kw['calibration_mode'],'auto')
            self.assertEqual(kw['seed_stage'],p.SEED_STAGE)
            return dict(final_time_ps=35.,decision={'action':'passes_screening'},last_directory=str(output))
        with patch.object(p,'prepare_run',side_effect=self.prepare), \
             patch.object(p,'run') as md, patch.object(p,'check_run',return_value=self.ok), \
             patch.object(p,'summarize_stage',return_value={}), \
             patch.object(p,'run_adaptive',side_effect=adaptive):
            result=p.run_pilot(self.source,self.output,**self.kw)
            md.assert_called_once()
            self.assertEqual(result['continuation_ps'],15.)
            self.assertEqual(json.loads((self.output/'final_decision.json').read_text()),result)
            self.assertFalse((self.source/'workflow_history.json').exists())

    def test_reject_budget(self):
        with patch.object(p,'prepare_run') as prep:
            with self.assertRaises(ValueError):
                p.run_pilot(self.source,self.output,maximum_time_ps=15.,**self.kw)
            prep.assert_not_called(); self.assertFalse(self.output.exists())

    def test_failed_pilot(self):
        bad=SimpleNamespace(ok=False,warnings=[],errors=['invalid run'])
        with patch.object(p,'prepare_run',side_effect=self.prepare), \
             patch.object(p,'run'), patch.object(p,'check_run',return_value=bad), \
             patch.object(p,'run_adaptive') as adaptive:
            with self.assertRaises(RuntimeError):
                p.run_pilot(self.source,self.output,**self.kw)
            adaptive.assert_not_called()
            rec=json.loads((self.output/'pilot/workflow_history.json').read_text())[0]
            self.assertEqual(rec['status'],'failed')
            self.assertFalse((self.output/'final_decision.json').exists())

    def test_restart_mode(self):
        def prepare_restart(source, path, files, **kw):
            self.assertEqual(source,self.source)
            self.assertEqual(kw['steps'],100000)
            return self.prepare(path)
        with patch.object(p,'check_run',return_value=self.ok), \
             patch.object(p,'prepare_continuation',side_effect=prepare_restart) as prep, \
             patch.object(p,'run') as md:
            p.run_pilot(self.source,self.output,restart=True,dry_run=True,**self.kw)
            prep.assert_called_once(); md.assert_not_called()


if __name__=='__main__':
    unittest.main()
