"""Regression tests for advisory-only thermal stagnation (no MD)."""
import unittest
import json
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
from tools.physical_controller import diagnose, propose
from tools.autonomous_workflow import main
from test_physical_controller import record


class AdvisoryTests(unittest.TestCase):
    def test_both_sides_and_no_mutation(self):
        for t in (290,310):
            h = [record(end) for end in (30,40,50)]
            for r in h:
                r['assessment']['statistics']['temperature_internal_K']['mean']=t
                r['trends']['temperature_internal_K']['mean_level']=t
            old=deepcopy(h)
            self.assertIsNone(diagnose(h[:2]))
            self.assertEqual(diagnose(h)['imbalance'], 'underheating' if t<300 else 'overheating')
            self.assertEqual(h,old)

    def test_budget_stop_is_diagnostic_only(self):
        h=[record(end) for end in (100,110,120)]
        h[-1]['decision']['action']='stop_budget'
        self.assertIsNotNone(diagnose(h))
        self.assertIsNone(propose(h))
        self.assertEqual(h[-1]['decision']['action'],'stop_budget')

    def test_progress_and_validation(self):
        h=[record(end) for end in (30,40,50)]
        h[0]['assessment']['statistics']['temperature_internal_K']['mean']=320
        self.assertIsNone(diagnose(h))
        h[0]['assessment']['statistics']['temperature_internal_K']['mean']=310
        h[-1]['simulation_validated']=False
        self.assertIsNone(diagnose(h))

    def test_convergence_precedence(self):
        h=[record(end) for end in (30,40,50)]
        h[-1]['decision']['action']='passes_screening'
        self.assertIsNone(diagnose(h))

    def test_autonomous_never_calls_fine(self):
        for outcome in ('stop_budget','passes_screening','stop_validation'):
            with TemporaryDirectory() as tmp:
                root=Path(tmp)/'run'; calls=[]
                def run_pilot(source, output, **kwargs):
                    calls.append((output,kwargs))
                    (output/'adaptive').mkdir(parents=True)
                    (output/'adaptive/workflow_history.json').write_text(json.dumps([record(30)]))
                    return dict(final_time_ps=30.,decision={'action':outcome,'reason':'mock'},last_directory=str(output/'last'))
                def dump(path,data): path.write_text(json.dumps(data))
                pilot=ModuleType('tools.pilot_workflow'); pilot.run_pilot=run_pilot
                adaptive=ModuleType('tools.adaptive_workflow'); adaptive.dump=dump
                with patch.dict(sys.modules,{'tools.pilot_workflow':pilot,'tools.adaptive_workflow':adaptive}), patch.object(sys,'argv',['autonomous','--restart-from',tmp,'--output',str(root)]):
                    main()
                self.assertEqual(len(calls),1)
                self.assertEqual(calls[0][0].name,'standard')
                self.assertIsNone(calls[0][1].get('boundary_hook'))
                self.assertEqual(calls[0][1]['maximum_time_ps'],120.)
                self.assertEqual(calls[0][1]['dt_fs'],.2)
                self.assertEqual(json.loads((root/'final_decision.json').read_text())['decision']['action'],outcome)

if __name__=='__main__': unittest.main()
