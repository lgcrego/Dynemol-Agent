"""Mode 2 with a supplied system structure (--structure): no packing."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dynemol_agent.errors import AgentError
from dynemol_agent.prepare_dynemol import prepare_dynemol, read_structure
from tests.test_prepare_dynemol import PRM, WAT_PSF

SIDE = 25.0


def water_box(path, n=400, side=SIDE, shuffle_residue=None, bad_type_at=None):
    """n waters on a cubic grid (spacing ~3 A), Dynemol-style records with elements."""
    k = 8
    a = side/k
    lines = [f'CRYST1{side:9.3f}{side:9.3f}{side:9.3f}  90.00  90.00  90.00 P 1           1']
    serial = 0
    for m in range(n):
        x, y, z = (m % k)*a, (m//k % k)*a, (m//(k*k))*a
        res = shuffle_residue if (shuffle_residue and m == n//2) else 'WAT'
        for t, el, dx, dy in (('OW', 'O', 0., 0.), ('HW', 'H', .957, 0.), ('HW', 'H', -.24, .927)):
            serial += 1
            if bad_type_at == serial:
                t = 'OW'
            lines.append(f'HETATM{serial:5d} {t:<4s} {res} A{m+1:4d}    '
                         f'{x+dx:8.3f}{y+dy:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}')
    lines += ['MASTER', 'END']
    Path(path).write_text('\n'.join(lines) + '\n')
    return path


class Structure(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.ff = self.d/'ff'; self.ff.mkdir()
        (self.ff/'WAT.psf').write_text(WAT_PSF)
        (self.ff/'input.prm').write_text(PRM)

    def test_prepare_from_structure(self):
        pdb = water_box(self.d/'system.pdb')
        m = prepare_dynemol(None, self.ff, self.d/'run', structure=pdb)
        self.assertEqual([(s['residue'], s['count']) for s in m['species']], [('WAT', 400)])
        self.assertEqual(m['box_A'], [SIDE]*3)
        self.assertIsNone(m['reference_density_g_cm3'])
        self.assertEqual(m['structure_source'], str(pdb.resolve()))
        self.assertFalse((self.d/'run/packing').exists())
        atoms = [l for l in (self.d/'run/input.pdb').read_text().splitlines() if l.startswith('ATOM')]
        self.assertEqual(len(atoms), 1200)
        self.assertIn('species(1) % N_of_molecules = 400', (self.d/'run/card.inpt').read_text())
        json.loads((self.d/'run/preparation.json').read_text())

    def test_components_must_match(self):
        pdb = water_box(self.d/'system.pdb')
        with self.assertRaisesRegex(AgentError, 'does not match'):
            prepare_dynemol([('WAT', None, 300)], self.ff, self.d/'run', structure=pdb)

    def test_species_blocks_must_be_consecutive(self):
        pdb = water_box(self.d/'system.pdb', shuffle_residue='XXX')
        with self.assertRaisesRegex(AgentError, 'more than one block'):
            read_structure(pdb)

    def test_every_molecule_repeats_the_template(self):
        pdb = water_box(self.d/'system.pdb', bad_type_at=602)
        with self.assertRaises(AgentError) as cm:
            prepare_dynemol(None, self.ff, self.d/'run', structure=pdb)
        self.assertIn('differs from the first WAT', cm.exception.problem)

    def test_box_must_exceed_twice_the_cutoff(self):
        pdb = water_box(self.d/'system.pdb')
        with self.assertRaisesRegex(AgentError, 'every side must be'):
            prepare_dynemol(None, self.ff, self.d/'run', structure=pdb, cutoff=13.)

    def test_cryst1_required(self):
        pdb = water_box(self.d/'system.pdb')
        pdb.write_text('\n'.join(l for l in pdb.read_text().splitlines() if not l.startswith('CRYST1')))
        with self.assertRaisesRegex(AgentError, 'CRYST1'):
            read_structure(pdb)


if __name__ == '__main__':
    unittest.main()
