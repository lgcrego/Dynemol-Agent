"""Expected failures say what is wrong, where, and how to fix it, without a traceback."""
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dynemol_agent.errors import AgentError
from dynemol_agent.liquid_workflow import check_single_molecule_pdb, known_override, prepare

ROOT = Path(__file__).resolve().parents[1]
GOOD = ('HETATM    1  O1  WAT     1       0.000   0.000   0.000  1.00  0.00           O\n'
        'HETATM    2  H1  WAT     1       0.957   0.000   0.000  1.00  0.00           H\n'
        'HETATM    3  H2  WAT     1      -0.240   0.927   0.000  1.00  0.00           H\n')
NO_ELEMENT = ('HETATM    1 HW   WAT     1       9.626   6.787  12.673\n'
              'HETATM    2 HW   WAT     1       9.626   8.420  12.673\n'
              'HETATM    3 OW   WAT     1      10.203   7.604  12.673\n')


class TestMessages(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pdb(self, text, name='m.pdb'):
        p = self.d/name
        p.write_text(text)
        return p

    def test_missing_element_names_lines_and_fix(self):
        with self.assertRaises(AgentError) as cm:
            check_single_molecule_pdb(self.pdb('HEADER\n' + NO_ELEMENT))
        msg = str(cm.exception)
        self.assertIn('3 of 3 atom records have no chemical symbol', msg)
        self.assertIn('columns 77-78', msg)
        self.assertIn('line 2: HETATM    1 HW', msg)      # file line numbers, header counted
        self.assertIn('--component RES COUNT', msg)
        self.assertNotIn('hydrogens', msg)

    def test_multiple_residues(self):
        text = GOOD + GOOD.replace('WAT     1', 'WAT     2')
        with self.assertRaisesRegex(AgentError, 'found 2'):
            check_single_molecule_pdb(self.pdb(text))

    def test_no_atoms(self):
        with self.assertRaisesRegex(AgentError, 'no ATOM or HETATM'):
            check_single_molecule_pdb(self.pdb('END\n'))

    def test_valid_pdb_passes(self):
        self.assertEqual(len(check_single_molecule_pdb(self.pdb(GOOD))), 3)

    def test_existing_output_directory(self):
        out = self.d/'run'
        out.mkdir()
        with self.assertRaises(AgentError) as cm:
            prepare(self.pdb(GOOD), out, residue='WAT', count=300, density=1.)
        self.assertIn('already exists', str(cm.exception))
        self.assertIn('rm -rf', str(cm.exception))

    def test_checks_happen_before_any_directory_is_created(self):
        out = self.d/'run'
        for kw in (dict(residue='wat', density=1.), dict(residue='WAT', density=-1.),
                   dict(residue='HOH', density=1.)):
            with self.assertRaises(AgentError):
                prepare('O', out, count=300, **kw)
        self.assertFalse(out.exists())

    def test_known_override_lookup(self):
        lib = ROOT/'overrides'/'DMS.frcmod'
        if not lib.is_file():
            self.skipTest('overrides/DMS.frcmod not present')
        self.assertEqual(known_override('DMS', []), lib)
        self.assertIsNone(known_override('DMS', [lib]))     # already supplied
        self.assertIsNone(known_override('ZZZ', []))

    def test_cli_prints_one_block_without_traceback(self):
        out = self.d/'run'
        cmd = [sys.executable, '-m', 'dynemol_agent.liquid_workflow', 'prepare', '--smiles', 'O',
               '--output', str(out), '--residue', 'wat', '--density', '1', '--count', '300']
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn('PREPARE FAILED [input]', r.stderr)
        self.assertIn('Fix:', r.stderr)
        self.assertNotIn('Traceback', r.stderr)
        r = subprocess.run(cmd + ['--debug'], cwd=ROOT, capture_output=True, text=True)
        self.assertIn('Traceback', r.stderr)


if __name__ == '__main__':
    unittest.main()
