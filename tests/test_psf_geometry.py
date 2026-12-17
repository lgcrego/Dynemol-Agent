"""Mode 2 without a structure file: the molecule is built from its PSF (dynemol_agent.psf_geometry)."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dynemol_agent.errors import AgentError
from dynemol_agent.prepare_dynemol import prepare_dynemol, read_psf
from dynemol_agent.psf_geometry import build_geometry, check_topology, elements_from_masses
from tests.test_prepare_dynemol import PRM, WAT_PDB, WAT_PSF, fake_packmol

HAVE_RDKIT = importlib.util.find_spec('rdkit') is not None

# Six-site acetonitrile (types as in Nikitin & Lyubartsev 2007), test data only.
ACN_PSF = """REMARKS acetonitrile ACN

         6 !NATOM
         1 SYS      1        ACN      N1       YN       -0.512600      14.0070
         2 SYS      1        ACN      C1       YC        0.491700      12.0110
         3 SYS      1        ACN      C2       CT       -0.550300      12.0110
         4 SYS      1        ACN      H1       HC        0.190400       1.0080
         5 SYS      1        ACN      H2       HC        0.190400       1.0080
         6 SYS      1        ACN      H3       HC        0.190400       1.0080

         5 !NBOND: bonds
         1    2    2    3    3    4    3    5
         3    6

         0 !NTHETA: angles

         0 !NPHI: dihedrals

         0 !NIMPHI: impropers
"""


def psf(text, tmp):
    path = Path(tmp)/'X.psf'
    path.write_text(text)
    return read_psf(path)


class TopologyChecks(unittest.TestCase):
    """Checks done before RDKit is needed."""
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)

    def test_elements_and_charge_from_psf(self):
        symbols, bonds, net = check_topology('ACN', psf(ACN_PSF, self.tmp.name))
        self.assertEqual(symbols, ['N', 'C', 'C', 'H', 'H', 'H'])
        self.assertEqual(bonds, [(1, 2), (2, 3), (3, 4), (3, 5), (3, 6)])
        self.assertEqual(net, 0)

    def test_united_atom_mass_is_refused(self):
        atoms = [dict(type='CH3', mass=15.035)]
        with self.assertRaises(AgentError) as cm:
            elements_from_masses('UAX', atoms)
        self.assertIn('not an element', '\n'.join(cm.exception.details))
        self.assertIn('--component RES RES.pdb COUNT', cm.exception.fix)

    def test_no_bonds_needs_a_pdb(self):
        text = ACN_PSF.replace('         5 !NBOND: bonds\n         1    2    2    3    3    4    3    5\n'
                               '         3    6\n', '         0 !NBOND: bonds\n')
        with self.assertRaises(AgentError) as cm:
            check_topology('ACN', psf(text, self.tmp.name))
        self.assertIn('no bonds', cm.exception.problem)

    def test_fragments_are_refused(self):
        text = ACN_PSF.replace('         5 !NBOND', '         4 !NBOND').replace(
            '         1    2    2    3    3    4    3    5\n         3    6\n',
            '         2    3    3    4    3    5    3    6\n')
        with self.assertRaises(AgentError) as cm:
            check_topology('ACN', psf(text, self.tmp.name))
        self.assertIn('2 separate fragments', cm.exception.problem)


@unittest.skipUnless(HAVE_RDKIT, 'RDKit not installed')
class BuildWithRDKit(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def test_acetonitrile_triple_bond_and_pdb(self):
        out = self.d/'ACN.pdb'
        info = build_geometry('ACN', psf(ACN_PSF, self.tmp.name), out, seed=7)
        self.assertEqual(info['formula'], 'C2H3N')
        self.assertEqual(info['bond_orders'].get('triple'), 1)
        atoms = [l for l in out.read_text().splitlines() if l.startswith('ATOM')]
        self.assertEqual([l[12:16].strip() for l in atoms], ['YN', 'YC', 'CT', 'HC', 'HC', 'HC'])
        self.assertEqual([l[76:78].strip() for l in atoms], ['N', 'C', 'C', 'H', 'H', 'H'])
        from dynemol_agent.liquid_workflow import check_single_molecule_pdb
        check_single_molecule_pdb(out)

    def test_water_from_psf(self):
        info = build_geometry('WAT', psf(WAT_PSF, self.tmp.name), self.d/'WAT.pdb')
        self.assertEqual(info['formula'], 'H2O')


class PrepareWithoutPDB(unittest.TestCase):
    """prepare_dynemol builds a component without a PDB (geometry builder mocked)."""
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.ff = self.d/'ff'; self.ff.mkdir()
        (self.ff/'WAT.psf').write_text(WAT_PSF)
        (self.ff/'input.prm').write_text(PRM)

    def test_component_without_pdb(self):
        def fake_build(residue, psf_data, output, seed=12345):
            Path(output).write_text(WAT_PDB)
            return dict(source=f'built from {residue}.psf', optimizer='MMFF94', net_charge=0,
                        formula='H2O', bond_orders={'single': 2}, smiles='O', seed=seed)
        with patch('dynemol_agent.psf_geometry.build_geometry', side_effect=fake_build), \
             patch('dynemol_agent.packmol.generate_structure', side_effect=fake_packmol):
            prepare_dynemol([('WAT', None, 400)], self.ff, self.d/'run', density=.997, tolerance=1.)
        manifest = json.loads((self.d/'run/preparation.json').read_text())
        species = manifest['species'][0]
        self.assertEqual(species['source'], 'built from WAT.psf')
        self.assertEqual(species['geometry']['formula'], 'H2O')
        self.assertTrue((self.d/'run/templates/WAT.pdb').is_file())


class ComponentOption(unittest.TestCase):
    def test_two_or_three_values(self):
        import argparse
        from dynemol_agent.liquid_workflow import _mode2_kwargs
        parser = argparse.ArgumentParser()
        a = argparse.Namespace(dynemol_ff=Path('ff'), component=[['ACN', '200'], ['WAT', 'W.pdb', '200']],
                               center=None, dwff_type=None, density=.85, smiles=None, residue=None,
                               frcmod=[], formula=None, temperature=300., pressure=1., cutoff=10.,
                               damping_wolf=.25, structure=None)
        kw = _mode2_kwargs(parser, a, 2., 1)
        self.assertEqual(kw['components'], [('ACN', None, 200), ('WAT', Path('W.pdb'), 200)])
        a.component = [['ACN']]
        with patch.object(parser, 'error', side_effect=SystemExit) as error, self.assertRaises(SystemExit):
            _mode2_kwargs(parser, a, 2., 1)
        self.assertIn('RES COUNT or RES PDB COUNT', error.call_args[0][0])


if __name__ == '__main__':
    unittest.main()
