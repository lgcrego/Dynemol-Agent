import unittest
from copy import deepcopy
from unittest.mock import patch
from tools.multiscale_controller import choose, relaxation_report, summary_block_count
from tools.controller import Policy
from tools.controller_lag import LagPolicy
from tools.physical_controller import diagnose
from test_physical_controller import record

class MultiscaleTests(unittest.TestCase):
    def run_case(self,label='slowly_approaching',error=40,elapsed=100,failed=('internal_temperature',),status='continue_relaxation',density=(.7,.8),tau=None,local='stagnating'):
        checks=dict.fromkeys(('numerical','thermal_description','adequate_duration','temperature','density','pressure','potential_energy','internal_temperature'),True)
        checks.update(dict.fromkeys(failed,False))
        a=dict(status=status,checks=checks,thermal=dict(status='available',metadata=dict(thermostat_type='molecular',atomic_dof=5400,temperature_dof=300)))
        trends={'temperature_internal_K':dict(classification=local,mean_error=40)}
        before=deepcopy(trends)
        with patch('tools.multiscale_controller.relaxation_report',return_value=dict(classification=label,recent_error_K=error,tau_ps=tau,remaining_ps=100 if tau else None)):
            d,r=choose(a,elapsed_ps=elapsed,density_range=density,trends=trends,policy=Policy(maximum_time_ps=120),lag_policy=LagPolicy(),records=[],dt_fs=.2)
        self.assertEqual(trends,before)
        return d,r
    def test_slow_far(self): self.assertEqual(self.run_case()[0].next_duration_ps,20)
    def test_slow_near(self): self.assertEqual(self.run_case(error=8)[0].next_duration_ps,10)
    def test_departure(self): self.assertEqual(self.run_case(label='departing')[0].next_duration_ps,5)
    def test_undetermined(self): self.assertEqual(self.run_case(label='undetermined')[0].next_duration_ps,10)
    def test_other_check_limits(self): self.assertEqual(self.run_case(failed=('internal_temperature','density'))[0].next_duration_ps,10)
    def test_budget(self): self.assertEqual(self.run_case(elapsed=110)[0].action,'stop_budget')
    def test_validation(self): self.assertEqual(self.run_case(density=(.1,.8))[0].action,'stop_validation')
    def test_convergence(self): self.assertEqual(self.run_case(failed=(),status='passes_screening')[0].action,'passes_screening')
    def test_forecast_advisory(self): self.assertEqual(self.run_case()[0],self.run_case(tau=80)[0])
    def test_missing_history(self): self.assertTrue(relaxation_report([dict(start_time_ps=0,duration_ps=20,status='completed',simulation_validated=True)],20)['unavailable'])
    def test_suppresses_false_advisory(self):
        h=[record(t) for t in (30,40,50)]
        self.assertIsNotNone(diagnose(h))
        h[-1]['relaxation_analysis']={'classification':'slowly_approaching'}
        self.assertIsNone(diagnose(h))
        h[-1]['relaxation_analysis']={'classification':'undetermined'}
        self.assertIsNone(diagnose(h))
        h[-1]['relaxation_analysis']={'classification':'stagnating'}
        self.assertIsNotNone(diagnose(h))

    def test_local_departure(self):
        d,r=self.run_case(local='departing'); self.assertEqual(d.next_duration_ps,5)
        self.assertEqual(r['classification'],'slowly_approaching')
    def test_early_local_approach(self):
        self.assertEqual(self.run_case(label='undetermined',local='approaching')[0].next_duration_ps,20)
    def test_forecast_steps(self):
        d,r=self.run_case(tau=80); self.assertEqual(r['estimated_steps_to_band'],500000)
        self.assertEqual(r['estimated_budget_shortfall_steps'],400000)
    def test_variable_segment_history(self):
        from tools.relaxation_analysis import history_blocks
        def stage(start,duration,n):
            return dict(start_time_ps=start,duration_ps=duration,dt_fs=.2,status='completed',simulation_validated=True,
                analysis=dict(block_scope='entire_stage',series=dict(nuclear=dict(samples=n*25,statistics=dict(temperature_internal_K=dict(blocks=[[0,340.]]*n))))))
        h=[stage(0,20,5),stage(20,10,5)] # legacy pilot + segment
        cursor=30.; prev=history_blocks(h)[0]
        for duration in (20,5,10,5,20,5):
            h.append(stage(cursor,duration,summary_block_count(duration))); cursor+=duration
            t,y=history_blocks(h); self.assertEqual(len(t),int(cursor//4)); self.assertEqual(t[:len(prev)],prev); prev=t
    def test_future_records_refused(self):
        r=relaxation_report([dict(start_time_ps=10,duration_ps=20)],20)
        self.assertTrue(r['unavailable']); self.assertIn('beyond',r['reason'])
    def test_persistence_requires_long_term_stagnation(self):
        h=[record(t) for t in (30,40,50)]
        h[0]['relaxation_analysis']={'classification':'slowly_approaching'}
        h[1]['relaxation_analysis']={'classification':'stagnating'}
        h[2]['relaxation_analysis']={'classification':'stagnating'}
        self.assertIsNone(diagnose(h))

    def test_shared_execution_loop_persists_boundary(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from contextlib import ExitStack
        import numpy as np
        from tools import adaptive_workflow as aw
        from tools.controller import Decision
        def summary(start,duration,n):
            x=start+(np.arange(n)+.5)*duration/n
            values=340-.25*x
            return dict(block_scope='entire_stage',series=dict(nuclear=dict(samples=n*25,
                statistics=dict(temperature_internal_K=dict(blocks=list(zip(x.tolist(),values.tolist())))))))
        seed=dict(start_time_ps=0.,duration_ps=20.,dt_fs=.2,status='completed',simulation_validated=True,
                  effective_card='temperature=300\n',analysis=summary(0,20,5))
        a=dict(status='continue_relaxation',checks=dict(numerical=True,thermal_description=True,
            adequate_duration=True,temperature=True,density=True,pressure=True,potential_energy=True,
            internal_temperature=False))
        local={'temperature_internal_K':dict(classification='stagnating',mean_error=30.)}
        ok=SimpleNamespace(ok=True,warnings=[],errors=[]); metadata=object()
        stream=MagicMock(); stream.process.return_value=([],{'elapsed_s':0.}); stream.checkpoint.return_value={}
        trends=MagicMock(); trends.append_csv.return_value=local
        current=SimpleNamespace(values=np.tile([300,330,.75,1.,-.5],(1000,1)),time_ps=20+np.arange(1,1001)*.02)
        with TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/'adaptive'; out.mkdir(); previous=root/'pilot'; previous.mkdir()
            def prepare(source,path,*args,**kwargs):
                path.mkdir(); (path/'card.inpt').write_text('temperature=300\n'); return ok
            def multiscale(assessment,raw_trends,time,raw,records):
                self.assertEqual(json.loads((out/'workflow_history.json').read_text())[-1]['status'],'analyzing')
                self.assertEqual(records[-1]['status'],'completed')
                return choose(assessment,elapsed_ps=time,density_range=(.75,.75),trends=raw_trends,
                    policy=Policy(maximum_time_ps=40),lag_policy=LagPolicy(),records=[seed]+records,dt_fs=.2)
            with ExitStack() as stack:
                for name,kwargs in (
                    ('tools.continuation.prepare_continuation',dict(side_effect=prepare)),
                    ('tools.run_validation.check_run',dict(return_value=ok)),
                    ('tools.dynemol.run',dict(return_value=None)),
                    ('tools.thermal.read_thermal_metadata',dict(return_value=metadata)),
                    ('tools.analysis.summarize_stage',dict(side_effect=lambda path,dt,**kw:summary(20,20,kw['blocks']))),
                    ('tools.kalman_analysis.load_observations',dict(return_value=current)),
                    ('tools.adaptive_workflow.write_csv',dict()),('tools.adaptive_workflow.write_noise_csv',dict()),
                    ('tools.adaptive_workflow.print_decision',dict()),('tools.adaptive_workflow.print_relaxation',dict())):
                    stack.enter_context(patch(name,**kwargs))
                result=aw.continue_segments(out,[],previous,20.,Decision('continue','pilot',20.),stream,trends,
                    lambda *args:(a,Decision('continue','legacy',10.),a),{'temperature':'300'},metadata,
                    .2,100,1000,(),'mock-launcher',multiscale=multiscale)
            r=json.loads((out/'workflow_history.json').read_text())[-1]
            self.assertEqual(result['final_time_ps'],40.)
            self.assertEqual(result['decision']['action'],'stop_budget')
            self.assertEqual(r['status'],'completed')
            self.assertEqual(r['relaxation_analysis']['classification'],'slowly_approaching')
            self.assertEqual(r['relaxation_analysis']['blocks'],10)
            self.assertEqual(r['trends'],local)
            self.assertEqual(len(r['analysis']['series']['nuclear']['statistics']['temperature_internal_K']['blocks']),40)
            self.assertNotIn('physical_intervention',r)
