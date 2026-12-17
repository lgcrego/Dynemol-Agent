"""Mode 1 starting geometry from SMILES (RDKit; skipped where RDKit is not installed)."""
from collections import Counter
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dynemol_agent.errors import AgentError

HAVE_RDKIT = importlib.util.find_spec('rdkit') is not None


@unittest.skipUnless(HAVE_RDKIT, 'RDKit not installed')
class Smiles(unittest.TestCase):
    def test_glycerol_structure(self):
        from dynemol_agent.liquid_workflow import atom_records, check_single_molecule_pdb
        from dynemol_agent.smiles_to_pdb import smiles_to_structure
        with TemporaryDirectory() as tmp:
            info = smiles_to_structure('OCC(O)CO', 'GOL', Path(tmp), seed=7)
            atoms = atom_records(info['pdb'])
            self.assertEqual(Counter(a[76:78].strip() for a in atoms), {'C': 3, 'H': 8, 'O': 3})
            self.assertEqual(info['formula'], 'C3H8O3')
            self.assertTrue(Path(info['sdf']).is_file())
            check_single_molecule_pdb(info['pdb'])

    def test_canonical_and_refusals(self):
        from dynemol_agent.smiles_to_pdb import canonical_smiles, smiles_to_structure
        self.assertEqual(canonical_smiles('C(C#N)'), canonical_smiles('CC#N'))
        with self.assertRaisesRegex(AgentError, 'cannot read'):
            canonical_smiles('C1CC')
        with self.assertRaisesRegex(AgentError, 'fragments'):
            canonical_smiles('CCO.O')
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(AgentError, 'formal charge'):
            smiles_to_structure('C[NH3+]', 'MAM', Path(tmp))


if __name__ == '__main__':
    unittest.main()
