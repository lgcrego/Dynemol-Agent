import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import importlib
from dynemol_agent.liquid_workflow import stage_frcmods, leap_script, checksum

class TestOverrides(unittest.TestCase):
    def test_no_override(self):
        self.assertEqual(leap_script('DMS',Path('DMS.mol2'),Path('DMS.frcmod'),[]),
            'source leaprc.gaff2\nmol = loadmol2 DMS.mol2\nloadamberparams DMS.frcmod\ncheck mol\nsaveamberparm mol DMS.prmtop DMS.inpcrd\nquit\n')
    def test_order_and_provenance(self):
        with TemporaryDirectory() as d:
            root=Path(d); amber=root/'amber'; amber.mkdir()
            a=root/'first file.frcmod'; b=root/'second.frcmod'
            a.write_text('first'); b.write_text('second')
            entries=stage_frcmods([a,b],amber)
            self.assertEqual([e['sha256'] for e in entries],[checksum(a),checksum(b)])
            self.assertEqual((root/entries[0]['file']).read_text(),'first')
            script=leap_script('DMS',Path('DMS.mol2'),Path('DMS.frcmod'),entries)
            self.assertIn('loadamberparams DMS.frcmod\nloadamberparams override_001.frcmod\nloadamberparams override_002.frcmod\ncheck mol',script)
            with self.assertRaises(FileExistsError): stage_frcmods([a],amber)
    def test_empty_override(self):
        with TemporaryDirectory() as d:
            root=Path(d); a=root/'empty'; a.touch()
            with self.assertRaises(ValueError): stage_frcmods([a],root)

class TestDiagnostics(unittest.TestCase):
    def test_conflicting_torsion(self):
        # Synthetic representation of distinct physical torsions sharing a type sequence.
        atoms=[NS(idx=i,name=f'A{i+1}',type=t,mass=1.,epsilon=.1,rmin=1.)
               for i,t in enumerate(['c3','s4','c3','h1','h1'])]
        def torsion(last,k):
            return NS(atom1=atoms[0],atom2=atoms[1],atom3=atoms[2],atom4=atoms[last],improper=False,
                      type=NS(phi_k=k,per=3,phase=0.,scee=1.2,scnb=2.))
        topology=NS(residues=[NS(name='DMS')],atoms=atoms,bonds=[],angles=[],
                    dihedrals=[torsion(3,0.),torsion(4,.2)],impropers=[],urey_bradleys=[],cmaps=[],adjusts=[])
        fake=NS(load_file=lambda *a,**kw:topology,topologyobjects=NS(DihedralTypeList=list))
        with patch.dict(sys.modules,{'parmed':fake}):
            # Load isolated module so a real ParmEd installation is not replaced permanently.
            spec=importlib.util.spec_from_file_location('diagnostic_converter',Path(__file__).resolve().parents[1]/'dynemol_agent/dynemol_ff.py')
            mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            with TemporaryDirectory() as d:
                out=Path(d)/'export'
                with self.assertRaises(ValueError) as cm: mod.export_dynemol('DMS.prmtop','DMS.inpcrd',out)
                msg=str(cm.exception)
                for value in ('Amber topology DMS.prmtop','proper dihedral','4:A4(H1)','5:A5(H1)','0.2','same types C3-S4-C3-H1','does not average','--frcmod'):
                    self.assertIn(value,msg)
                self.assertFalse(out.exists())

if __name__=='__main__': unittest.main()
