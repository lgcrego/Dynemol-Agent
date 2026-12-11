"""Test the prescribed intervention without launching MD."""
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import pilot_workflow as p
from tools.adaptive_workflow import COLUMNS, segment_steps
from tools.kalman_adaptive import Adaptation
from tools.controller_lag import LagPolicy, recommend_lag


class InterventionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root/'source'; self.source.mkdir()
        self.output = root/'output'
        launcher = root/'launcher'; launcher.touch()
        (self.source/'card.inpt').write_text('''DRIVER = MM_Dynamics
file_type = structure
file_format = pdb
t_i = 0.d0
t_f = 10
n_t = 50000
thermostat = Berendsen
temperature = 300.d0
pressure = 1.d0
thermal_relaxation_time = 0.1
pressure_relaxation_time = 0.05
MM_log_step = 100
MM_frame_step = 1000
read_velocities = true
''')
        for name in ('input.prm', 'ACN.psf'):
            (self.source/name).touch()
        self.cal = root/'calibration.json'
        self.cal.write_text(json.dumps(dict(columns=COLUMNS,
            observation_covariance='diagonal', settings=asdict(Adaptation()),
            runs=[dict(name='adaptive_avg_0.5ps_L_5ps',reference=[0]*5,
                       scale=[1]*5,normalized_R=[[int(i==j) for j in range(5)] for i in range(5)])])))
        self.ok = SimpleNamespace(ok=True, warnings=[], errors=[])
        self.lag = LagPolicy(short_ps=2.5, normal_ps=5., long_ps=10.)
        self.kw = dict(forcefield_names=('input.prm','ACN.psf'), restart=True,
            launcher=launcher, pilot_ps=5., maximum_time_ps=22.5,
            dt_fs=.1, thermostat_ps=.1, barostat_ps=.1, log_step_override=200,
            frame_step_override=1000, lag_policy=self.lag, calibration_path=self.cal)

    def prepare(self, source, path, files, **kw):
        self.assertEqual(source,self.source)
        self.assertEqual(kw['duration_ps'],5.)
        self.assertEqual(kw['steps'],50000)
        self.assertEqual(kw['updates'],dict(thermal_relaxation_time=.1,
            pressure_relaxation_time=.1,mm_log_step=200,mm_frame_step=1000))
        path.mkdir(parents=True)
        (path/'card.inpt').write_text('mock prepared card')
        return self.ok

    def test_preflight(self):
        with patch.object(p,'check_run',return_value=self.ok), \
             patch.object(p,'prepare_continuation',side_effect=self.prepare), \
             patch.object(p,'run') as md:
            result=p.run_pilot(self.source,self.output,dry_run=True,**self.kw)
            self.assertEqual(result['dt_fs'],.1)
            self.assertEqual(result['calibration_mode'],'external')
            self.assertFalse(self.output.exists()); md.assert_not_called()

    def test_handoff(self):
        def adaptive(source, output, **kw):
            record=json.loads((source/'workflow_history.json').read_text())[0]
            self.assertEqual(record['start_time_ps'],0.)
            self.assertEqual(record['cumulative_time_ps'],5.)
            self.assertEqual(record['dt_fs'],.1)
            self.assertEqual(kw['calibration_mode'],'external')
            self.assertEqual(kw['calibration_path'],self.cal)
            self.assertEqual(kw['lag_policy'],self.lag)
            self.assertEqual(kw['maximum_time_ps'],22.5)
            self.assertEqual(kw['assessment_window_ps'],20.)
            return dict(final_time_ps=20.,decision={'action':'stop_budget'},last_directory=str(output))
        with patch.object(p,'check_run',return_value=self.ok), \
             patch.object(p,'prepare_continuation',side_effect=self.prepare), \
             patch.object(p,'run'), patch.object(p,'summarize_stage',return_value={}), \
             patch.object(p,'run_adaptive',side_effect=adaptive):
            result=p.run_pilot(self.source,self.output,**self.kw)
            self.assertEqual(result['continuation_ps'],15.)

    def test_lags(self):
        for label,error,expected in [('departing',10.,2.5),('stagnating',10.,5.),('approaching',30.,10.)]:
            lag,_=recommend_lag('continue_relaxation',('internal_temperature',),
                {'temperature_internal_K':dict(classification=label,mean_error=error)},lag_policy=self.lag)
            self.assertEqual(lag,expected)
            self.assertEqual(segment_steps(lag,.1,200,1000),int(lag*10000))

    def test_short_pilot_requires_calibration(self):
        kw=dict(self.kw,calibration_path=None)
        with self.assertRaises(ValueError):
            p.run_pilot(self.source,self.output,**kw)


if __name__=='__main__':
    unittest.main()
