import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
from dynemol_agent.ambertools import normalize_mol2_charges, parameterize_molecule


def mol2(charges):
    return ('@<TRIPOS>MOLECULE\nTEST\n'+f'{len(charges)} 0 1 0 0\n'
            +'SMALL\nbcc\n@<TRIPOS>ATOM\n'+''.join(
                f'{i} C{i} 0 0 0 c3 1 TST {q} KEEP\n'
                for i,q in enumerate(charges,1))+'@<TRIPOS>BOND\n')


class ChargeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'raw.mol2'
        self.output = self.root/'out.mol2'

    def normalize(self, charges, target=0):
        self.source.write_text(mol2(charges))
        return normalize_mol2_charges(self.source,self.output,target)

    def test_dmso(self):
        r=self.normalize(['-0.130800','0.268600','-0.506200','-0.130800']+['0.083367']*6)
        self.assertAlmostEqual(r['residual_before_e'],.001002)
        self.assertEqual(r['final_charge_e'],0)
        self.assertAlmostEqual(r['uniform_correction_e'],-.0001002)
        self.assertEqual(self.output.read_text().count('0.083266800000 KEEP'),6)
        self.assertEqual(self.source.read_text().count('0.083367 KEEP'),6)

    def test_accept(self):
        r=self.normalize(['0.1','-0.100001'])
        self.assertEqual(r['action'],'accepted')
        self.assertEqual(self.source.read_bytes(),self.output.read_bytes())

    def test_boundary(self):
        self.assertEqual(self.normalize(['.01'])['final_charge_e'],0)

    def test_reject(self):
        with self.assertRaises(ValueError): self.normalize(['.010001'])
        self.assertFalse(self.output.exists())

    def test_ion(self):
        self.assertAlmostEqual(self.normalize(['.5001','.5001'],1)['final_charge_e'],1)

    def test_nonfinite(self):
        with self.assertRaises(ValueError): self.normalize(['NaN'])

    def test_missing_charge(self):
        self.source.write_text(mol2(['0']).replace('0 KEEP',''))
        with self.assertRaises(ValueError): normalize_mol2_charges(self.source,self.output)

    def test_no_overwrite(self):
        self.output.write_text('keep')
        with self.assertRaises(FileExistsError): self.normalize(['0'])
        self.assertEqual(self.output.read_text(),'keep')

    def test_pipeline(self):
        pdb=self.root/'molecule.pdb'; pdb.write_text('END\n')
        def fake(command, workdir, logfile):
            if command[0]=='antechamber':
                (workdir/command[command.index('-o')+1]).write_text(mol2(['.001']))
            else:
                self.assertIn('0.000000000000', (workdir/'DMS.mol2').read_text())
                (workdir/'DMS.frcmod').write_text('MASS\n')
        with patch('dynemol_agent.ambertools.run_command', side_effect=fake):
            a,b=parameterize_molecule(pdb,'DMS',self.root/'amber')
        self.assertTrue(a.exists() and b.exists())
        self.assertEqual(json.loads((a.parent/'charge_normalization.json').read_text())['action'],'normalized')
        self.assertTrue((a.parent/'DMS.raw.mol2').exists())

if __name__=='__main__': unittest.main()
