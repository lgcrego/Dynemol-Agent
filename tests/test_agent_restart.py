"""Synthetic integration tests for the Python/Fortran restart contract.

Run from Dynemol-Agent: python3 -m tests.test_agent_restart
No Dynemol execution, original files or simulations are modified.
"""
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

from dynemol_agent.dynemol import (run, prepare_run, inspect_coordinate_restart,
                           AGENT_METADATA, COORDS_INPUT, COORDS_OUTPUT)
from dynemol_agent.continuation import prepare_continuation
from dynemol_agent.run_validation import check_run

CARD = '''DRIVER = MM_Dynamics
file_type = structure
file_format = pdb
t_i = 0.d0
t_f = 0.001
n_t = 10
PBC = [ 1 , 1 , 1 ]
N_of_species = 1
N_of_molecules = 1
species(1) % residue = ACN
species(1) % N_of_molecules = 1
species(1) % N_of_atoms = 2
species(1) % flex = true
thermostat = Berendsen
temperature = 300.d0
thermal_relaxation_time = 0.1d0
pressure = 1.d0
pressure_relaxation_time = 0.1d0
cutoff_radius = 10.d0
damping_Wolf = 0.25d0
driver_MM = MM_Dynamics
read_velocities = true
MM_input_format = GAFF
MM_log_step = 10
MM_frame_step = 10
'''
CELL = 'CRYST1'+''.join(f'{x:9.3f}' for x in (30.,30.,30.))+''.join(f'{90.:7.2f}' for _ in range(3))
ATOMS = tuple(f'ATOM  {i:5d} {sym:<4} ACN X{1:4d}    {float(i):8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{0.:6.2f}          {el:>2}'
              for i,sym,el in [(1,'C1','C'),(2,'N1','N')])
PDB = '\n'.join((CELL,*ATOMS,'MASTER','END'))+'\n'


def checkpoint(path, *, step=10, count=2, xyz=1.123456789012345, endian='<'):
    path.parent.mkdir(exist_ok=True)
    with path.open('wb') as f:
        f.write(struct.pack(endian+'8siii3d',b'DYNCOORD',1,count,step,30.123456789,30.,30.))
        for i in range(1,count+1):
            f.write(struct.pack(endian+'ii3s2s2s3d',i,1,b'ACN',b'C1',b'C ',xyz,0.,0.))


class AgentRestartTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'legacy'
        self.source.mkdir()
        for name, text in [('card.inpt',CARD),('input.pdb',PDB),('velocity_MM.out','0 0 0\n0 0 0\n'),('ACN.psf','dummy'),('input.prm','dummy')]:
            (self.source/name).write_text(text)
        self.complete(self.source)
        self.launcher = self.root/'launcher.sh'
        self.launcher.write_text('printf "%s %s\\n" "$AGENT" "$AGENT_RESUME"\n')

    def complete(self, root):
        (root/'frames.pdb').write_text('TITLE     t = 0.001000\n'+CELL+'\nMODEL       10\n'+'\n'.join(ATOMS)+'\nMASTER\nEND\n')
        (root/'velocity_MM.out').write_text('0 0 0\n0 0 0\n')
        (root/'log.trunk').mkdir(exist_ok=True)
        (root/'log.trunk/MM_log.out').write_text('Potential Energy (gmx-like): -1\n')
        (root/'ancillary.trunk').mkdir(exist_ok=True)
        (root/'ancillary.trunk/nuclear_dyn.dat').write_text('10 300 1 -2 -1\n')
        (root/'launcher_run.log').write_text('10 300 1 -2 -1\n')

    def prepare(self, source, name):
        target = self.root/name
        result = prepare_continuation(source,target,[source/'ACN.psf',source/'input.prm'],duration_ps=.001,steps=10,system_kind='periodic')
        return target, result

    def test_legacy_seed(self):
        self.assertTrue(check_run(self.source).ok, check_run(self.source).errors)
        target, result = self.prepare(self.source,'pilot')
        self.assertTrue(result.ok)
        self.assertTrue(any('Legacy source' in w for w in result.warnings))
        self.assertFalse((target/COORDS_INPUT).exists())
        with patch.dict(os.environ,{'AGENT':'OFF','AGENT_RESUME':'ON'}):
            run(target,self.launcher)
            self.assertEqual(os.environ['AGENT'],'OFF')
            self.assertEqual(os.environ['AGENT_RESUME'],'ON')
        self.assertEqual((target/'launcher_run.log').read_text().strip(),'ON OFF')
        self.complete(target)
        self.assertFalse(check_run(target).ok)
        checkpoint(target/COORDS_OUTPUT)
        self.assertTrue(check_run(target).ok,check_run(target).errors)

    def test_proton_transfer_renumbering(self):
        """Dissociative water: residue numbers in frames may change; identity ignores them."""
        moved = [ATOMS[0], ATOMS[1][:22] + f'{2:4d}' + ATOMS[1][26:30] + '   2.500   0.500   0.000' + ATOMS[1][54:]]
        (self.source/'frames.pdb').write_text('TITLE     t = 0.001000\n'+CELL+'\nMODEL       10\n'+'\n'.join(moved)+'\nMASTER\nEND\n')
        with self.assertRaisesRegex(ValueError, 'identity/order'):
            self.prepare(self.source, 'plain')
        (self.source/'card.inpt').write_text(CARD + 'use_DWFF_type = DIFFUSE\n')
        target, result = self.prepare(self.source, 'dwff')
        self.assertTrue(result.ok, result.errors)
        atoms = [l for l in (target/'input.pdb').read_text().splitlines() if l.startswith('ATOM')]
        self.assertEqual(atoms[1][22:26], f'{1:4d}')                    # original numbering kept
        self.assertEqual(atoms[1][30:54], '   2.500   0.500   0.000')   # final coordinates
        self.assertEqual(atoms[1][76:78].strip(), 'N')

    def test_binary_transfer_and_environment(self):
        checkpoint(self.source/COORDS_OUTPUT)
        target, result = self.prepare(self.source,'next')
        self.assertTrue(result.ok)
        self.assertEqual((target/COORDS_INPUT).read_bytes(),(self.source/COORDS_OUTPUT).read_bytes())
        run(target,self.launcher)
        self.assertEqual((target/'launcher_run.log').read_text().strip(),'ON ON')
        self.complete(target)
        checkpoint(target/COORDS_OUTPUT)
        self.assertTrue(check_run(target).ok,check_run(target).errors)
        shutil.rmtree(target/'sandbox.trunk')
        self.assertFalse(check_run(target).ok)
        with self.assertRaises(FileNotFoundError): self.prepare(target,'bad')
        self.assertFalse((self.root/'bad').exists())

    def test_missing_or_changed_input_fails_before_launch(self):
        checkpoint(self.source/COORDS_OUTPUT)
        target,_ = self.prepare(self.source,'next')
        (target/COORDS_INPUT).unlink()
        with self.assertRaises(FileNotFoundError): run(target,self.launcher)
        self.assertFalse((target/'launcher_run.log').exists())
        checkpoint(target/COORDS_INPUT,xyz=2.345)
        with self.assertRaisesRegex(ValueError,'checksum'): run(target,self.launcher)
        self.assertFalse((target/'launcher_run.log').exists())

    def test_invalid_checkpoint(self):
        path = self.source/COORDS_OUTPUT
        for kwargs in ({'step':9},{'count':3},{'xyz':float('nan')}):
            with self.subTest(kwargs=kwargs):
                checkpoint(path,**kwargs)
                self.assertFalse(check_run(self.source).ok)
                with self.assertRaises(ValueError): self.prepare(self.source,'bad')
        checkpoint(path)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError): inspect_coordinate_restart(path)
        checkpoint(path)
        with path.open('ab') as f: f.write(b'x')
        with self.assertRaises(ValueError): inspect_coordinate_restart(path)

    def test_binary_endianness(self):
        path=self.source/COORDS_OUTPUT
        for endian in ('<','>'):
            checkpoint(path,endian=endian)
            self.assertEqual(inspect_coordinate_restart(path,expected_atoms=2,expected_step=10)['box'][0],30.123456789)

    def test_stale_output_rejected(self):
        target,_=self.prepare(self.source,'pilot')
        checkpoint(target/COORDS_OUTPUT)
        with self.assertRaises(FileExistsError): run(target,self.launcher)


if __name__=='__main__': unittest.main(verbosity=2)
