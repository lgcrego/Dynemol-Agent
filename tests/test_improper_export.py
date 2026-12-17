"""Offline converter tests and optional actual ParmEd CLB integration test."""
import importlib.util
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace as NS, ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'clb_impropers'
TOP, XYZ = FIXTURE / 'CLB.prmtop', FIXTURE / 'CLB.inpcrd'


def raw_flags(path=TOP):
    """Independent fixed-width parser for the supplied Amber fixture only."""
    flags = {}
    for m in re.finditer(r'%FLAG (\w+)[^\n]*\n%FORMAT\(([^)]*)\)[^\n]*\n(.*?)(?=%FLAG|\Z)',
                         path.read_text(), re.S):
        key, fmt, body = m.groups()
        w = int(re.search(r'[aAiIeEfF](\d+)', fmt)[1])
        flags[key] = [line[i:i+w].strip() for line in body.splitlines()
                      for i in range(0, len(line), w) if line[i:i+w].strip()]
    return flags


def records(flags, stem, length):
    for ending in ('INC_HYDROGEN', 'WITHOUT_HYDROGEN'):
        values = list(map(int, flags[f'{stem}_{ending}']))
        yield from (values[i:i+length] for i in range(0, len(values), length))


def raw_dihedrals(flags):
    for row in records(flags, 'DIHEDRALS', 5):
        ids = tuple(abs(i)//3+1 for i in row[:4])
        t = row[4]-1
        term = (float(flags['DIHEDRAL_FORCE_CONSTANT'][t]),
                float(flags['DIHEDRAL_PERIODICITY'][t]),
                math.degrees(float(flags['DIHEDRAL_PHASE'][t])))
        yield ids, row[3] < 0, row[2] < 0, t, term


class DihedralTypeList(list):
    pass


def raw_fixture_structure():
    """Minimal ParmEd-like test double built from actual CLB raw records.

    Not a substitute for loading real Amber files with ParmEd in production.
    """
    f = raw_flags()
    atoms = []
    ntypes = int(f['POINTERS'][1])
    for i, (name, typ, mass, atomic, charge, t) in enumerate(zip(
            f['ATOM_NAME'], f['AMBER_ATOM_TYPE'], f['MASS'], f['ATOMIC_NUMBER'],
            f['CHARGE'], f['ATOM_TYPE_INDEX'])):
        t = int(t)-1
        k = int(f['NONBONDED_PARM_INDEX'][t*ntypes+t])-1
        a, b = float(f['LENNARD_JONES_ACOEF'][k]), float(f['LENNARD_JONES_BCOEF'][k])
        atoms.append(NS(idx=i, name=name, type=typ, mass=float(mass),
                        atomic_number=int(atomic), charge=float(charge)/18.2223,
                        epsilon=b*b/(4*a), rmin=(2*a/b)**(1/6)/2))
    def interaction(row, names, params):
        t = row[-1]-1
        return NS(**dict(zip(names, (atoms[abs(x)//3] for x in row[:-1]))),
                  type=NS(**{name: conv(float(f[key][t])) for name, key, conv in params}))
    bonds = [interaction(r, ('atom1','atom2'), [('k','BOND_FORCE_CONSTANT',float),
              ('req','BOND_EQUIL_VALUE',float)]) for r in records(f,'BONDS',3)]
    angles = [interaction(r, ('atom1','atom2','atom3'), [('k','ANGLE_FORCE_CONSTANT',float),
               ('theteq','ANGLE_EQUIL_VALUE',math.degrees)]) for r in records(f,'ANGLES',4)]
    dihedrals = [NS(**dict(zip(('atom1','atom2','atom3','atom4'), (atoms[i-1] for i in ids))),
                    improper=imp, ignore_end=skip or imp,
                    type=NS(phi_k=term[0],per=term[1],phase=term[2],
                            scee=float(f['SCEE_SCALE_FACTOR'][t]),scnb=float(f['SCNB_SCALE_FACTOR'][t])))
                 for ids,imp,skip,t,term in raw_dihedrals(f)]
    coords = list(map(float, ' '.join(XYZ.read_text().splitlines()[2:]).split()))
    return NS(atoms=atoms,residues=[NS(name='CLB')],bonds=bonds,angles=angles,
              dihedrals=dihedrals,impropers=[],urey_bradleys=[],cmaps=[],adjusts=[],
              coordinates=[coords[i:i+3] for i in range(0,len(coords),3)])


def load_converter_with_double(structure):
    pmd = ModuleType('parmed')
    pmd.load_file = lambda *args, **kwargs: structure
    pmd.topologyobjects = NS(DihedralTypeList=DihedralTypeList)
    pmd.periodic_table = NS(Element={1:'H',6:'C',17:'Cl'})
    spec = importlib.util.spec_from_file_location('_improper_export_under_test', ROOT/'dynemol_agent/dynemol_ff.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'parmed':pmd}):
        spec.loader.exec_module(module)
    return module


def psf_groups(path, name, width):
    lines = path.read_text().splitlines()
    i = next(i for i,l in enumerate(lines) if '!'+name in l)
    n = int(lines[i].split()[0]); vals=[]
    for l in lines[i+1:]:
        if not l.strip() or '!' in l: break
        vals.extend(map(int,l.split()))
    assert len(vals)==n*width, (name, n, vals)
    return [tuple(vals[i:i+width]) for i in range(0,len(vals),width)]


def improper_output(psf, prm):
    # Independent reproduction of GAFF_order in the reader and flag1/flag2.
    def read_order(t): return (t[2],t[1],t[0],t[3])
    flags = raw_flags()
    atom_types = [s.upper() for s in flags['AMBER_ATOM_TYPE']]
    lines = prm.read_text().splitlines()
    params = [(read_order(l.split()[:4]), tuple(map(float,l.split()[4:])))
              for l in lines[lines.index('IMPROPERS')+1:lines.index('NONBONDED')]]
    out = []
    for row in psf_groups(psf, 'NIMPHI', 4):
        ids = read_order(row)
        a,b,c,d = (atom_types[i-1] for i in ids)
        terms = [v for key,v in params if key in ((a,b,c,d),(a,c,b,d))]
        out.append((ids, terms))
    return out, params


class ImproperExportTests(unittest.TestCase):
    def setUp(self):
        self.structure = raw_fixture_structure()
        self.mod = load_converter_with_double(self.structure)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)/'export'

    def export(self):
        return self.mod.export_dynemol(TOP,XYZ,self.out)

    def check_clb(self, psf, prm):
        source = {ids:term for ids,imp,_,_,term in raw_dihedrals(raw_flags()) if imp}
        out,params = improper_output(psf,prm)
        self.assertEqual(len(psf_groups(psf,'NPHI',4)),24)
        self.assertEqual(len(out),6)
        self.assertEqual(len(params),2)
        self.assertEqual(set(ids for ids,_ in out),set(source))
        for ids,terms in out:
            self.assertEqual(len(terms),1)
            for a,b in zip(terms[0],source[ids]):
                self.assertAlmostEqual(a,b,places=7)

    def test_clb_raw_fixture_export(self):
        psf,prm,_ = self.export()
        self.check_clb(psf,prm)

    def test_no_improper(self):
        self.structure.dihedrals = [d for d in self.structure.dihedrals if not d.improper]
        psf,prm,_ = self.export()
        self.assertEqual(len(psf_groups(psf,'NPHI',4)),24)
        self.assertEqual(psf_groups(psf,'NIMPHI',4),[])
        self.assertIn('IMPROPERS\nNONBONDED\n',prm.read_text())

    def test_inverse_permutation(self):
        self.assertEqual(self.mod._gaff_improper_order((1,2,3,4)),(3,2,1,4))
        self.assertEqual(self.mod._gaff_improper_order(self.mod._gaff_improper_order((1,2,3,4))),(1,2,3,4))

    def test_matching_equivalence(self):
        key=self.mod._improper_type_key
        self.assertEqual(key(('A','B','C','D')),key(('A','C','B','D')))
        self.assertNotEqual(key(('A','B','C','D')),key(('D','C','B','A')))

    def test_conflicting_improper_types(self):
        d = next(d for d in self.structure.dihedrals if d.improper)
        d.type.phi_k=2.2
        with self.assertRaisesRegex(ValueError,'improper dihedral'):
            self.export()
        self.assertFalse(self.out.exists())

    def test_multiple_terms(self):
        for d in self.structure.dihedrals:
            if d.improper:
                d.type=DihedralTypeList([d.type,NS(phi_k=0.5,per=1,phase=0,scee=0,scnb=0)])
        psf,prm,_=self.export()
        out,params=improper_output(psf,prm)
        self.assertEqual(len(out),6)
        self.assertEqual(len(params),4)
        self.assertTrue(all(len(terms)==2 for _,terms in out))

    def test_too_many_terms(self):
        d=next(d for d in self.structure.dihedrals if d.improper)
        d.type=DihedralTypeList([d.type]*6)
        with self.assertRaisesRegex(ValueError,'five improper'):
            self.export()

    def test_harmonic_rejected(self):
        self.structure.impropers=[object()]
        with self.assertRaisesRegex(NotImplementedError,'Harmonic improper'):
            self.export()

    def test_unsupported_phase_rejected(self):
        next(d for d in self.structure.dihedrals if d.improper).type.phase=90
        with self.assertRaisesRegex(NotImplementedError,'periodic improper'):
            self.export()

    def test_proper_scaling_still_enforced(self):
        next(d for d in self.structure.dihedrals if not d.improper).type.scee=1.0
        with self.assertRaisesRegex(ValueError,'1-4 scaling'):
            self.export()

    def test_nonbonded_graph_matches_amber(self):
        f=raw_flags(); n=len(f['ATOM_NAME']); graph=[set() for _ in range(n)]
        for a,b,_ in records(f,'BONDS',3):
            graph[a//3].add(b//3); graph[b//3].add(a//3)
        scaled,excluded=set(),set()
        for i in range(n):
            d={i:0}; frontier={i}
            for k in range(1,4):
                frontier=set().union(*(graph[x] for x in frontier))-d.keys()
                d.update({x:k for x in frontier})
            scaled.update((i+1,j+1) for j,k in d.items() if j>i and k==3)
            excluded.update((i+1,j+1) for j,k in d.items() if j>i and 1<=k<=3)
        amber_scaled={tuple(sorted((ids[0],ids[3]))) for ids,imp,skip,_,_ in raw_dihedrals(f) if not imp and not skip}
        ex=list(map(int,f['EXCLUDED_ATOMS_LIST'])); offset=0; amber_ex=set()
        for i,c in enumerate(map(int,f['NUMBER_EXCLUDED_ATOMS']),1):
            amber_ex.update(tuple(sorted((i,j))) for j in ex[offset:offset+c] if j); offset+=c
        self.assertEqual(scaled,amber_scaled)
        self.assertEqual(excluded,amber_ex)
        self.assertEqual(len(scaled),21)
        self.assertEqual(n*(n-1)//2-len(excluded),15)

    def test_real_parmed_clb(self):
        try:
            import parmed
        except ImportError:
            self.skipTest('ParmEd not installed')
        spec=importlib.util.spec_from_file_location('_actual_clb_export',ROOT/'dynemol_agent/dynemol_ff.py')
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        psf,prm,_=mod.export_dynemol(TOP,XYZ,self.out)
        self.check_clb(psf,prm)

if __name__=='__main__': unittest.main()
