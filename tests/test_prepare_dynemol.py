"""Mode 2 preparation (dynemol_agent.prepare_dynemol): consistency checks and a mocked packing."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dynemol_agent.errors import AgentError
from dynemol_agent.prepare_dynemol import prepare_dynemol, read_prm, read_psf

# A generic three-atom species (types OW, HW, HW) used only as test data.
WAT_PDB = '\n'.join([
    'ATOM      1   OW WAT A   1       0.000   0.000   0.000  1.00  0.00           O',
    'ATOM      2   HW WAT A   1       0.957   0.000   0.000  1.00  0.00           H',
    'ATOM      3   HW WAT A   1      -0.240   0.927   0.000  1.00  0.00           H',
    'END']) + '\n'
WAT_PSF = """REMARKS Water WAT

         3 !NATOM
         1 SYS      1        WAT      OW       OW       -0.834000       16.000
         2 SYS      1        WAT      $$       HW        0.417000       1.0080
         3 SYS      1        WAT      $$       HW        0.417000       1.0080

        2 !NBOND: bonds
        1     2             1     3

        1 !NTHETA: angles
        2    1    3

        0 !NPHI: dihedrals

        0 !NIMPHI: impropers
"""
PRM = """FF-sets
      2           2.0        1.2

ATOMS
MASS   571 OW      16.00000
MASS  1142 HW       1.00800

BONDS
OW     HW      450.00     0.9572      flexible TIP3P

ANGLES
HW     OW     HW      55.00     104.52     *           flexible TIP3P

DIHEDRALS

IMPROPERS

NONBONDED
OW         LJ     0.152100       1.768200     0.076050       1.768200
HW         LJ     0.046000       0.224500     0.023000       0.224500
"""


def fake_packmol(molecules, box, workdir, tolerance=2., seed=1, periodic=True, centered=()):
    """Molecules on a cubic lattice; centred structures at the box centre."""
    workdir = Path(workdir); workdir.mkdir()
    total = sum(molecules.values())
    k = int(np.ceil(total ** (1/3))); a = box[0]/k
    sites = iter([(i+.5)*a, (j+.5)*a, (l+.5)*a] for i in range(k) for j in range(k) for l in range(k))
    out, serial, res = [], 0, 0
    for path, n in molecules.items():
        lines = [l for l in Path(path).read_text().splitlines() if l.startswith('ATOM')]
        xyz = np.array([[float(l[30+8*c:38+8*c]) for c in range(3)] for l in lines])
        xyz -= xyz.mean(axis=0)
        for _ in range(n):
            res += 1
            origin = np.array(box)/2 if Path(path) in {Path(c) for c in centered} else np.array(next(sites))
            for l, p in zip(lines, xyz + origin):
                serial += 1
                out.append(f'{l[:6]}{serial:5d}{l[11:22]}{res:4d}{l[26:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{l[54:]}')
    (workdir/'packed.pdb').write_text('\n'.join(out) + '\nEND\n')
    return workdir/'packed.pdb'


class PrepareDynemolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.ff = self.d/'ff'; self.ff.mkdir()
        (self.ff/'WAT.psf').write_text(WAT_PSF)
        (self.ff/'input.prm').write_text(PRM)
        self.wat = self.d/'WAT.pdb'
        self.wat.write_text(WAT_PDB)

    def run_prepare(self, components, **kw):
        with patch('dynemol_agent.packmol.generate_structure', side_effect=fake_packmol):
            return prepare_dynemol(components, self.ff, self.d/'run', density=kw.pop('density', .997),
                                   tolerance=kw.pop('tolerance', 1.), **kw)

    def test_readers(self):
        psf = read_psf(self.ff/'WAT.psf')
        self.assertEqual([a['type'] for a in psf['atoms']], ['OW', 'HW', 'HW'])
        self.assertEqual(psf['bonds'], [(1, 2), (1, 3)])
        self.assertEqual(psf['angles'], [(2, 1, 3)])
        prm = read_prm(self.ff/'input.prm')
        self.assertEqual(prm['bonds'], {('OW', 'HW')})
        self.assertEqual(prm['lj'], {'OW', 'HW'})

    def test_water_box(self):
        m = self.run_prepare([('WAT', self.wat, 400)])
        run = self.d/'run'
        self.assertEqual(m['species'][0]['count'], 400)
        self.assertEqual(m['forcefield_files'], ['input.prm', 'WAT.psf'])
        self.assertAlmostEqual(m['box_A'][0], 22.896, places=3)
        card = (run/'card.inpt').read_text()
        self.assertIn('species(1) % residue = WAT', card)
        self.assertIn('N_of_molecules = 400', card)
        atoms = [l for l in (run/'input.pdb').read_text().splitlines() if l.startswith('ATOM')]
        self.assertEqual(len(atoms), 1200)
        self.assertEqual(json.loads((run/'preparation.json').read_text())['residue'], 'WAT')

    def test_solute_centred_and_mixture_card(self):
        # A second "solute" species: one water-like molecule named SOL fixed at the centre.
        (self.ff/'SOL.psf').write_text(WAT_PSF.replace('WAT', 'SOL'))
        sol = self.d/'sol.pdb'
        sol.write_text(self.wat.read_text().replace('WAT', 'SOL'))
        m = self.run_prepare([('SOL', sol, 1), ('WAT', self.wat, 400)], center='SOL')
        self.assertEqual([s['residue'] for s in m['species']], ['SOL', 'WAT'])
        self.assertNotIn('residue', m)
        card = (self.d/'run/card.inpt').read_text()
        self.assertIn('N_of_species = 2', card)
        self.assertIn('N_of_molecules = 401', card)
        first = [l for l in (self.d/'run/input.pdb').read_text().splitlines() if l.startswith('ATOM')][:3]
        centre = np.mean([[float(l[30+8*c:38+8*c]) for c in range(3)] for l in first], axis=0)
        np.testing.assert_allclose(centre, np.array(m['box_A'])/2, atol=.002)

    def test_type_order_mismatch(self):
        bad = self.d/'bad.pdb'
        lines = self.wat.read_text().splitlines()
        bad.write_text('\n'.join([lines[1], lines[0], lines[2], 'END']) + '\n')
        with self.assertRaisesRegex(AgentError, 'differ from the PSF types'):
            self.run_prepare([('WAT', bad, 400)])
        self.assertFalse((self.d/'run').exists())

    def test_missing_parameter(self):
        (self.ff/'input.prm').write_text(PRM.replace('HW     OW     HW      55.00', '!removed'))
        with self.assertRaises(AgentError) as cm:
            self.run_prepare([('WAT', self.wat, 400)])
        self.assertIn('angle HW-OW-HW', str(cm.exception))

    def test_net_charge(self):
        (self.ff/'WAT.psf').write_text(WAT_PSF.replace('-0.834000', '-0.800000'))
        with self.assertRaisesRegex(AgentError, 'net charge'):
            self.run_prepare([('WAT', self.wat, 400)])

    def test_box_too_small_and_centre_count(self):
        with self.assertRaisesRegex(AgentError, 'half the box'):
            self.run_prepare([('WAT', self.wat, 100)])
        with self.assertRaisesRegex(AgentError, 'count 1'):
            self.run_prepare([('WAT', self.wat, 400)], center='WAT')

    def test_missing_psf(self):
        with self.assertRaisesRegex(AgentError, 'HTZ.psf is missing'):
            self.run_prepare([('HTZ', self.wat, 1), ('WAT', self.wat, 400)])

    def test_chemical_symbols_required(self):
        plain = self.d/'plain.pdb'
        plain.write_text('\n'.join(l[:54] for l in WAT_PDB.splitlines() if l.startswith('ATOM')) + '\nEND\n')
        with self.assertRaises(AgentError) as cm:
            self.run_prepare([('WAT', plain, 400)])
        self.assertIn('no chemical symbol', str(cm.exception))
        self.assertIn('chemical symbol in columns 77-78', str(cm.exception))
        self.assertFalse((self.d/'run').exists())

    def test_symbol_must_agree_with_psf_mass(self):
        self.wat.write_text(WAT_PDB.replace('           O', '           N'))
        with self.assertRaisesRegex(AgentError, 'do not agree with the PSF masses'):
            self.run_prepare([('WAT', self.wat, 400)])

    def test_shifted_columns(self):
        shifted = self.d/'shifted.pdb'
        shifted.write_text('\n'.join(l[:17] + ' ' + l[17:] for l in self.wat.read_text().splitlines()
                                     if l.startswith('ATOM')) + '\nEND\n')
        with self.assertRaisesRegex(AgentError, 'fields shifted'):
            self.run_prepare([('WAT', shifted, 400)])

    def test_packmol_error_is_shown(self):
        import os, stat
        from dynemol_agent.packmol import generate_structure
        fake = self.d/'bin'; fake.mkdir()
        exe = fake/'packmol'
        exe.write_text('#!/bin/sh\necho " ERROR: Could not open file. Could not find file: x.pdb"\nexit 171\n')
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        with self.assertRaises(RuntimeError) as cm:
            generate_structure({self.wat: 2}, (20., 20., 20.), self.d/'pack', executable=str(exe))
        self.assertIn('exit code 171', str(cm.exception))
        self.assertIn('Could not find file: x.pdb', str(cm.exception))

    def test_cutoff_and_damping_options(self):
        m = self.run_prepare([('WAT', self.wat, 400)], cutoff=11., damping=.2)
        card = (self.d/'run/card.inpt').read_text()
        self.assertIn('cutoff_radius = 11.d0', card)
        self.assertIn('damping_Wolf = 0.2d0', card)
        self.assertEqual((m['cutoff_radius_A'], m['damping_wolf_per_A']), (11., .2))

    def test_box_must_exceed_twice_the_cutoff(self):
        with self.assertRaises(AgentError) as cm:          # 400 molecules: 22.9 A box < 2 x 12 A
            self.run_prepare([('WAT', self.wat, 400)], cutoff=12.)
        self.assertIn('between 24 and 100 A', str(cm.exception))
        self.assertIn('--cutoff', str(cm.exception))
        with self.assertRaisesRegex(AgentError, 'damping-wolf'):
            self.run_prepare([('WAT', self.wat, 400)], damping=-.1)

    def test_default_card_values(self):
        from dynemol_agent.liquid_workflow import write_card
        write_card(self.d/'c.inpt', 'ABC', 100, 12, 300., 1.)
        card = (self.d/'c.inpt').read_text()
        self.assertIn('cutoff_radius = 10.d0', card)
        self.assertIn('damping_Wolf = 0.25d0', card)


HOH_PSF = """REMARKS dissociative water

         3 !NATOM
         1 SYS      1        HOH      OX       OX        0.000000       16.000
         2 SYS      1        HOH      $$       HX        0.000000       1.0080
         3 SYS      1        HOH      $$       HX        0.000000       1.0080

        0 !NBOND: bonds

        0 !NTHETA: angles

        0 !NPHI: dihedrals

        0 !NIMPHI: impropers
"""
HOH_PRM = PRM + """OX         LJ     0.152100       1.768200     0.076050       1.768200
HX         LJ     0.046000       0.224500     0.023000       0.224500

SPECIALPAIRS
!atom1  atom2    type
OX       HX     DWFF
OX       OX     DWFF
HX       HX     DWFF
"""


class DWFFTests(PrepareDynemolTests.__bases__[0]):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.ff = self.d/'ff'; self.ff.mkdir()
        (self.ff/'HOH.psf').write_text(HOH_PSF)
        (self.ff/'input.prm').write_text(HOH_PRM)
        self.hoh = self.d/'HOH.pdb'
        self.hoh.write_text(WAT_PDB.replace(' OW WAT', ' OX HOH').replace(' HW WAT', ' HX HOH'))

    def run_prepare(self, **kw):
        with patch('dynemol_agent.packmol.generate_structure', side_effect=fake_packmol):
            return prepare_dynemol([('HOH', self.hoh, 400)], self.ff, self.d/'run', density=.997,
                                   tolerance=1., **kw)

    def test_dwff_water(self):
        m = self.run_prepare(dwff_type='diffuse')
        self.assertEqual(m['dwff_type'], 'DIFFUSE')
        self.assertEqual(m['net_charge'], 0.)
        self.assertIn('use_DWFF_type = DIFFUSE', (self.d/'run/card.inpt').read_text())

    def test_hoh_needs_dwff_type(self):
        with self.assertRaisesRegex(AgentError, 'dissociative water'):
            self.run_prepare()

    def test_bonded_terms_rejected(self):
        (self.ff/'HOH.psf').write_text(HOH_PSF.replace('0 !NBOND: bonds', '2 !NBOND: bonds\n        1     2             1     3'))
        (self.ff/'input.prm').write_text(HOH_PRM.replace('BONDS\n', 'BONDS\nOX     HX      450.00     0.9572\n'))
        with self.assertRaisesRegex(AgentError, 'no bonded terms'):
            self.run_prepare(dwff_type='diffuse')

    def test_special_pairs_required(self):
        (self.ff/'input.prm').write_text(HOH_PRM.replace('HX       HX     DWFF\n', ''))
        with self.assertRaisesRegex(AgentError, 'special pairs'):
            self.run_prepare(dwff_type='diffuse')

    def test_unknown_type(self):
        with self.assertRaisesRegex(AgentError, 'Unknown --dwff-type'):
            self.run_prepare(dwff_type='rigid')


if __name__ == '__main__':
    unittest.main()


class PrmDuplicates(unittest.TestCase):
    """An atom type or parameter defined twice with different values stops preparation."""
    def check(self, extra_nonbonded='', extra_bonds='', extra_dihedrals=''):
        from dynemol_agent.prepare_dynemol import read_prm, check_prm_duplicates
        text = PRM.replace('\nBONDS\n', '\nBONDS\n' + extra_bonds)
        if 'NONBONDED' in text:
            text = text.replace('NONBONDED\n', 'NONBONDED\n' + extra_nonbonded, 1)
        if extra_dihedrals:
            text = text.replace('\nDIHEDRALS\n', '\nDIHEDRALS\n' + extra_dihedrals)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'input.prm'
            path.write_text(text)
            check_prm_duplicates(read_prm(path), path)

    def test_conflicting_lj_stops(self):
        with self.assertRaises(AgentError) as cm:
            self.check(extra_nonbonded='HW         LJ     0.999000      0.500000     0.000000      0.500000\n')
        self.assertIn('NONBONDED HW', cm.exception.details[0])
        self.assertIn('rename the type', cm.exception.fix)

    def test_conflicting_bond_in_reverse_order_stops(self):
        with self.assertRaisesRegex(AgentError, 'different values'):
            self.check(extra_bonds='HW     OW      300.00     1.0000\n')

    def test_identical_repeat_is_a_note(self):
        with patch('builtins.print') as printed:
            self.check(extra_bonds='OW     HW      450.00     0.9572\n')
        self.assertIn('identical', printed.call_args[0][0])
