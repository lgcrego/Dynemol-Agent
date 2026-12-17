"""Thermal groups: DWFF water (each atom a group) mixed with ordinary molecules.

Dynemol's molecular thermostat treats an ordinary molecule as one group (its centre of
mass) and every atom of a DWFF (HOH) molecule as a group of its own. The agent's
topology, warm start, internal-T reassignment and metadata checks must use the same groups.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dynemol_agent import relax_internal_T as q
from dynemol_agent.equilibration import RollingAssessment
from dynemol_agent.thermal import read_thermal_metadata, thermal_groups

HOH_PSF = """PSF

         3 !NATOM
         1 SYS      1        HOH      O        OX       -0.820000      15.9990
         2 SYS      1        HOH      H1       HX        0.410000       1.0080
         3 SYS      1        HOH      H2       HX        0.410000       1.0080

         0 !NBOND: bonds
"""
ACN_PSF = """PSF

         6 !NATOM
         1 SYS      1        ACN      N1       YN       -0.512600      14.0070
         2 SYS      1        ACN      C1       YC        0.491700      12.0110
         3 SYS      1        ACN      C2       CT       -0.550300      12.0110
         4 SYS      1        ACN      H1       HC        0.190400       1.0080
         5 SYS      1        ACN      H2       HC        0.190400       1.0080
         6 SYS      1        ACN      H3       HC        0.190400       1.0080

         5 !NBOND: bonds
"""
N_HOH, N_ACN = 20, 10


def make_mixture(root):
    """card.inpt, input.pdb and PSFs of N_HOH HOH + N_ACN ACN (coordinates irrelevant)."""
    root = Path(root)
    (root/'HOH.psf').write_text(HOH_PSF)
    (root/'ACN.psf').write_text(ACN_PSF)
    (root/'card.inpt').write_text(
        'N_of_species = 2\n'
        f'species(1)%residue = HOH\nspecies(1)%N_of_molecules = {N_HOH}\nspecies(1)%N_of_atoms = 3\n'
        'species(1)%flex = T\n'
        f'species(2)%residue = ACN\nspecies(2)%N_of_molecules = {N_ACN}\nspecies(2)%N_of_atoms = 6\n'
        'species(2)%flex = T\n')
    lines, n = [], 0
    for res, size, count in (('HOH', 3, N_HOH), ('ACN', 6, N_ACN)):
        for m in range(count):
            for _ in range(size):
                n += 1
                lines.append(f'ATOM  {n:5d}  X   {res} A{m+1:4d}    {0:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00')
    (root/'input.pdb').write_text('\n'.join(lines) + '\nEND\n')
    return root


class MixtureTopology(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.top = q.read_topology(make_mixture(self.tmp.name))

    def test_groups(self):
        top = self.top
        self.assertEqual(top.n_molecules, N_HOH + N_ACN)
        self.assertEqual(top.n_groups, 3*N_HOH + N_ACN)               # 70 groups
        self.assertEqual(top.internal_dof, 3*(3*N_HOH + 6*N_ACN) - 3*top.n_groups)  # ACN only: 150
        sizes = np.bincount(top.group)
        self.assertTrue(np.all(sizes[:3*N_HOH] == 1))                # water atoms
        self.assertTrue(np.all(sizes[3*N_HOH:] == 6))                # acetonitrile molecules

    def test_warm_start_and_temperatures(self):
        v = q.warm_start(self.top, 300., np.random.default_rng(3))
        t = q.temperatures(v, self.top)
        self.assertAlmostEqual(t['internal_K'], 300., places=8)       # acetonitrile internal motion
        kg = self.top.masses*q.IMOL
        np.testing.assert_allclose((kg[:, None]*v).sum(axis=0), 0., atol=1e-30)

    def test_reassign_leaves_water_atoms(self):
        v = q.warm_start(self.top, 300., np.random.default_rng(4))
        v[3*N_HOH:] *= 0.9                                            # cool acetonitrile
        new = q.reassign(v, self.top, 300., np.random.default_rng(5))
        np.testing.assert_allclose(new[:3*N_HOH], v[:3*N_HOH], rtol=0, atol=1e-12)
        self.assertAlmostEqual(q.temperatures(new, self.top)['internal_K'], 300., places=8)
        np.testing.assert_allclose(q._com_velocities(new, self.top)[0], q._com_velocities(v, self.top)[0],
                                   rtol=0, atol=1e-9)


class PureDWFFTopology(unittest.TestCase):
    def test_no_internal_motion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'HOH.psf').write_text(HOH_PSF)
            (root/'card.inpt').write_text('N_of_species = 1\nspecies(1)%residue = HOH\n'
                                          'species(1)%N_of_molecules = 4\nspecies(1)%N_of_atoms = 3\n')
            (root/'input.pdb').write_text(''.join(
                f'ATOM  {3*m+i+1:5d}  X   HOH A{m+1:4d}    {0:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00\n'
                for m in range(4) for i in range(3)) + 'END\n')
            top = q.read_topology(root)
            self.assertEqual((top.n_groups, top.internal_dof), (12, 0))
            v = q.warm_start(top, 300., np.random.default_rng(1))
            t = q.temperatures(v, top)
            self.assertIsNone(t['internal_K'])
            self.assertAlmostEqual(t['com_K']*(3*12)/(3*12-3), 300., places=8)
            with self.assertRaisesRegex(ValueError, 'No internal motion'):
                q.reassign(v, top, 300., np.random.default_rng(2))


class Metadata(unittest.TestCase):
    def test_groups_read_from_dynemol(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/'log.trunk').mkdir()
            (Path(tmp)/'log.trunk/thermal_metadata.dat').write_text(
                'thermostat_algorithm = Berendsen\nthermostat_type = molecular\n'
                'temperature_dof = 210\natomic_dof = 360\nactive_atoms = 120\nactive_molecules = 30\n'
                'thermal_groups = 70\ndwff_atom_groups = 60\n')
            m = read_thermal_metadata(tmp)
        self.assertEqual((m.groups, m.internal_dof, m.dwff_atom_groups), (70, 150, 60))

    def test_older_metadata_groups_are_molecules(self):
        meta = dict(thermostat_type='molecular', active_molecules=100)
        self.assertEqual(thermal_groups(meta), 100)

    def test_rolling_window_accepts_mixture(self):
        meta = dict(thermostat_algorithm='Berendsen', thermostat_type='molecular', temperature_dof=210,
                    atomic_dof=360, active_atoms=120, active_molecules=30, thermal_groups=70,
                    dwff_atom_groups=60)
        stage = dict(status='insufficient_duration', checks=dict(numerical=True, thermal_description=True,
                     adequate_duration=False),
                     thermal=dict(status='available', metadata=meta, total_atoms=120), warnings=[])
        t = np.arange(1, 1001)*.02
        z = np.tile([300., 300., 1., 1., -.5], (len(t), 1))
        a = RollingAssessment(20.).append(t, z, stage)
        self.assertEqual(a['status'], 'passes_screening')


if __name__ == '__main__':
    unittest.main()
