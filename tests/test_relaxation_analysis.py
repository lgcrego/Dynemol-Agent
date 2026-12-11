import unittest
import numpy as np
from tools.relaxation_analysis import analyze,history_blocks,Settings

class TestRelaxation(unittest.TestCase):
    def setUp(self): self.t=np.arange(1.,100.,2.)
    def test_cooling_exponential(self):
        r=analyze(self.t,300+160*np.exp(-self.t/70))
        self.assertEqual(r['classification'],'slowly_approaching'); self.assertAlmostEqual(r['tau_ps'],70,places=2)
    def test_heating_symmetry(self):
        r=analyze(self.t,300-160*np.exp(-self.t/70)); self.assertEqual(r['classification'],'slowly_approaching'); self.assertAlmostEqual(r['tau_ps'],70,places=2)
    def test_plateau(self):
        r=analyze(self.t,285+0*self.t);self.assertEqual(r['classification'],'stagnating');self.assertIsNone(r['tau_ps'])
    def test_linear(self):
        r=analyze(self.t,420-.5*self.t);self.assertEqual(r['classification'],'slowly_approaching');self.assertIsNone(r['tau_ps']);self.assertEqual(r['fit']['best_model'],'linear')
    def test_departing(self):
        r=analyze(self.t,320+.5*self.t);self.assertEqual(r['classification'],'departing');self.assertIsNone(r['tau_ps'])
    def test_near(self): self.assertEqual(analyze(self.t,300+0*self.t)['classification'],'near_target')
    def test_short(self): self.assertEqual(analyze(self.t[:3],np.ones(3)*330)['classification'],'undetermined')
    def test_gap(self):
        with self.assertRaises(ValueError): analyze(np.delete(self.t,3),np.ones(49)*330)
    def test_nonfinite(self):
        with self.assertRaises(ValueError): analyze(self.t,np.ones(50)*np.nan)
    def test_noisy_unresolved(self):
        r=analyze(self.t,330+10*np.sin(self.t*.7));self.assertIsNone(r['tau_ps']);self.assertNotEqual(r['classification'],'near_target')
    def test_target_crossing(self):
        y=300+20*np.sin(self.t*.1);r=analyze(self.t,y);self.assertIsNone(r['tau_ps'])
    def test_block_coarsening_and_regime_reset(self):
        def stage(start,dur,dt):
            return {'start_time_ps':start,'duration_ps':dur,'dt_fs':dt,'status':'completed','simulation_validated':True,'analysis':{'block_scope':'entire_stage','series':{'nuclear':{'samples':100,'statistics':{'temperature_internal_K':{'blocks':[[0,300+i] for i in range(5)]}}}}}}
        t,y=history_blocks([stage(0,20,.2),stage(20,10,.2),stage(30,10,.2)]); self.assertEqual(len(t),10);self.assertAlmostEqual(y[-1],303.5)
        t,y=history_blocks([stage(0,20,.2),stage(20,10,.1)]);self.assertEqual(len(t),5);self.assertEqual(t[0],21)
    def test_odd_boundary_preserves_history(self):
        def stage(start,dur):
            return {'start_time_ps':start,'duration_ps':dur,'dt_fs':.2,'status':'completed','simulation_validated':True,'analysis':{'block_scope':'entire_stage','series':{'nuclear':{'samples':100,'statistics':{'temperature_internal_K':{'blocks':[[0,300+i] for i in range(5)]}}}}}}
        records=[stage(0,20)]+[stage(t,10) for t in range(20,120,10)]
        previous=[]
        for i in range(1,len(records)+1):
            t,y=history_blocks(records[:i]); end=records[i-1]['start_time_ps']+records[i-1]['duration_ps']
            self.assertEqual(len(t),int(end//4))
            self.assertEqual(t[:len(previous)],previous)
            previous=t
        self.assertEqual(t[-1],118.)
    def test_nondefault_target(self):
        r=analyze(self.t,350+0*self.t,Settings(target=350));self.assertEqual(r['classification'],'near_target')
if __name__=='__main__': unittest.main()
