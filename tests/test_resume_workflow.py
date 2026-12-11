"""Resume regression tests using synthetic observations, no MD launcher."""
import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tools import resume_workflow as r
from tools.adaptive_workflow import StreamingTrend, dump, write_csv
from tools.kalman_adaptive import Adaptation
from tools.kalman_analysis import Observations


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name); self.out=self.root/'adaptive'; self.out.mkdir()
        pilot=self.root/'pilot'; pilot.mkdir()
        self.meta=SimpleNamespace(active_molecules=100)
        thermal=dict(status='available',total_atoms=600,metadata=dict(
            thermostat_algorithm='Berendsen',thermostat_type='molecular',
            temperature_dof=300,atomic_dof=1800,active_atoms=600,active_molecules=100))
        self.stage_a=dict(checks=dict(numerical=True,thermal_description=True),
            thermal=thermal,status='insufficient_duration',warnings=[])
        stream=StreamingTrend((np.array([300.,310.,.74,1.,-.55]),
            np.array([5.,3.,.0001,.2,.001]),np.eye(5),Adaptation()))
        rolling=r.RollingAssessment(20.); trends=r.TrendHistory(); self.data={}; history=[]
        previous=None
        for i in range(4):
            name='stage_00_pilot' if i==0 else f'stage_{i:02d}_adaptive'
            path=(pilot if i==0 else self.out)/name; path.mkdir()
            (path/'card.inpt').write_text('t_i=0\nt_f=5\nn_t=50000\ntemperature=300\npressure=1\nthermal_relaxation_time=.1\npressure_relaxation_time=.1\nMM_log_step=200\nMM_frame_step=1000\n')
            (path/'input.prm').write_text('same FF')
            t=i*5+np.arange(1,251)*.02
            z=np.column_stack([300+np.sin(t),310+np.cos(t),.74+1e-5*np.sin(t),1+.01*np.cos(t),-.55+.0001*np.sin(t)])
            data=Observations(t,z,np.zeros(len(t),int),(name,),('synthetic',))
            self.data[name]=data
            b,res=stream.process(data)
            csv=self.out/'seed_kalman.csv' if i==0 else path/'kalman.csv'
            write_csv(csv,data,b,res)
            a=rolling.append(t,z,self.stage_a); tr=trends.append_csv(csv,(i+1)*5.,stage=name)
            rec=dict(stage=name,relative_directory=name,status='completed',simulation_validated=True,
                start_time_ps=i*5.,duration_ps=5.,cumulative_time_ps=(i+1)*5.,dt_fs=.1,steps=50000,
                previous_directory=str(previous),assessment=a,trends=tr)
            if i==0:
                dump(pilot/'workflow_history.json',[rec]); dump(self.out/'seed_checkpoint.json',stream.checkpoint())
            else:
                history.append(rec); dump(path/'kalman_checkpoint.json',stream.checkpoint())
            previous=path
        self.checkpoint=stream.checkpoint(); self.stream=stream
        self.last=previous
        lag=r.LagPolicy(short_ps=2.5,normal_ps=5.,long_ps=10.)
        policy=r.Policy(continuation_ps=5.,maximum_time_ps=22.5)
        decision=r.decide_adaptive(a,simulation_validated=True,elapsed_ps=20.,density_range=(.7399,.7401),trends=tr,policy=policy,lag_policy=lag)
        self.assertEqual(decision.action,'stop_budget')
        history[-1]['decision']=asdict(decision); dump(self.out/'workflow_history.json',history)
        final=dict(final_time_ps=20.,last_directory=str(previous),decision=asdict(decision))
        dump(self.out/'final_decision.json',final)
        dump(self.root/'final_decision.json',dict(final,pilot_ps=5.,continuation_ps=15.,maximum_time_ps=22.5))
        dump(self.out/'adaptive_config.json',dict(source=str(pilot),seed_stage='stage_00_pilot',
            forcefield_names=['input.prm'],dt_fs=.1,target_temperature=300.,target_pressure=1.,
            thermostat_relaxation_ps=.1,barostat_relaxation_ps=.1,lag_policy=asdict(lag),policy=asdict(policy),assessment_window_ps=20.))
        dump(self.root/'pilot_config.json',dict(launcher='mock-launcher'))
        ok=SimpleNamespace(ok=True,errors=[],warnings=[])
        for name,kwargs in [('check_run',dict(return_value=ok)),('prepare_continuation',dict(return_value=ok)),
            ('read_thermal_metadata',dict(return_value=self.meta)),('assess_run',dict(return_value=self.stage_a)),
            ('load_observations',dict(side_effect=lambda base,records,initial_time_ps:self.data[records[0]['stage']]))]:
            p=patch.object(r,name,**kwargs); p.start(); self.addCleanup(p.stop)

    def test_dry_run(self):
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch.object(r,'continue_segments') as launch:
            report=r.resume(self.root,20.,dry_run=True); launch.assert_not_called()
        self.assertEqual(report['maximum_time_ps'],40.)
        self.assertEqual(report['first_steps'],50000)
        self.assertEqual(report['restored_window']['samples'],1000)
        self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_handoff_and_checkpoint(self):
        def execute(out,history,previous,elapsed,decision,stream,trends,assessment,*args,**kwargs):
            self.assertEqual(len(history),3); self.assertEqual(elapsed,20.)
            self.assertTrue(callable(kwargs.get('multiscale')))
            self.assertIn('relaxation_analysis',json.loads((self.root/'resume_from_20ps.json').read_text()))
            self.assertEqual(previous,self.last); self.assertTrue(r.same(stream.checkpoint(),self.checkpoint))
            t=20+np.arange(1,251)*.02; z=np.tile([300.,310.,.74,1.,-.55],(250,1))
            d=Observations(t,z,np.zeros(250,int),('next',),('synthetic',))
            _,x=stream.process(d); _,y=self.stream.process(d)
            np.testing.assert_allclose(x['levels'],y['levels']); np.testing.assert_allclose(x['q_next'],y['q_next'])
            a,dec,_=assessment(previous,50000,t,z,{},25.)
            self.assertEqual(a['window']['samples'],1000); self.assertAlmostEqual(a['window']['first_sample_ps'],5.02)
            self.assertEqual(dec.action,'continue')
            return dict(final_time_ps=25.,last_directory=str(previous),decision=asdict(dec))
        with patch.object(r,'continue_segments',side_effect=execute):
            result=r.resume(self.root,20.)
        self.assertEqual(result['maximum_time_ps'],40.); self.assertEqual(result['continuation_ps'],20.)
        self.assertTrue((self.root/'resume_from_20ps.json').is_file()); self.assertFalse((self.root/'resume_in_progress.json').exists())

    def test_reject_changed_physics(self):
        p=self.last/'card.inpt'; p.write_text(p.read_text().replace('pressure_relaxation_time=.1','pressure_relaxation_time=.05'))
        with self.assertRaisesRegex(ValueError,'Physical regime changed'):
            r.resume(self.root,20.,dry_run=True)

    def test_reject_changed_history(self):
        p=self.out/'workflow_history.json'; h=json.loads(p.read_text()); h[-1]['assessment']['statistics']['temperature_internal_K']['mean']+=1
        dump(p,h)
        with self.assertRaisesRegex(ValueError,'Reconstructed assessment'):
            r.resume(self.root,20.,dry_run=True)


if __name__=='__main__':
    unittest.main()
