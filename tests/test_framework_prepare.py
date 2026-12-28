"""prepare-framework end to end with model AmberTools (and, later, a model Dynemol)."""
import json
import math
from unittest.mock import patch

import numpy as np
import pytest

from dynemol_agent import framework as F
from dynemol_agent import framework_prepare as fp
from test_framework import polyphenylene, write_prmtop


def chain_xyz(tmp_path, cells=6):
    c = F.replicate(polyphenylene(), cells, 1)
    c = F.Cell(c.el, c.xyz, np.diag([c.M[0, 0], 30., 30.]))      # a chain: periodic along x only
    path = tmp_path / 'chain.xyz'
    path.write_text(f'{c.n}\nchain\n' + ''.join(f'T_{k} {v[0]} {v[1]} {v[2]}\n' for k, v in zip('abc', c.M))
                    + ''.join(f'{e} {p[0]} {p[1]} {p[2]}\n' for e, p in zip(c.el, c.xyz)))
    return path


def read_mol2(path):
    atoms, bonds, sec = [], [], None
    for line in open(path):
        if line.startswith('@<TRIPOS>'):
            sec = line.strip()
        elif line.split() and sec == '@<TRIPOS>ATOM':
            f = line.split()
            atoms.append((f[1], np.array([float(x) for x in f[2:5]]), f[5], float(f[8])))
        elif line.split() and sec == '@<TRIPOS>BOND':
            f = line.split()
            bonds.append((int(f[1]) - 1, int(f[2]) - 1))
    return atoms, bonds


class Tools:
    """Model antechamber, parmchk2, tleap and export_dynemol.

    antechamber: C -0.1 + charge_shift, H 0.15, shifted uniformly to a neutral fragment;
    tleap: a prmtop whose r0 is each bond's length in periodic.mol2.
    """

    def __init__(self, charge_shift=0.):
        self.calls, self.charge_shift = [], charge_shift

    def run(self, command, workdir, log):
        self.calls.append((command[0], workdir.name, list(command)))
        if command[0] == 'antechamber':
            atoms, bonds = read_mol2(workdir / 'fragment.mol2')
            el = [a[0][0] for a in atoms]
            q = np.array([0.15 if e == 'H' else -0.1 + self.charge_shift for e in el])
            q -= q.sum() / len(q)
            types = ['ha' if e == 'H' else 'ca' for e in el]
            F.write_mol2(workdir / 'fragment_bcc.mol2', 'T', 'FRG', el, [a[1] for a in atoms], types, q, bonds)
        elif command[0] == 'parmchk2':
            (workdir / 'fragment.frcmod').write_text('remark\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n\nIMPROPER\n\nNONBON\n')
        elif command[0] == 'tleap':
            atoms, bonds = read_mol2(workdir / 'periodic.mol2')
            box = [float(x) for x in (workdir / 'tleap.in').read_text().split('set COF box {')[1].split('}')[0].split()]
            r0 = []
            for a, b in bonds:
                d = atoms[b][1] - atoms[a][1]
                d -= np.array(box) * np.round(d / np.array(box))
                r0.append(float(np.linalg.norm(d)))
            write_prmtop(workdir / 'COF.prmtop', [a[2] for a in atoms], [(a, b, k) for k, (a, b) in enumerate(bonds)],
                         k=[300.] * len(bonds), r0=r0)
            (workdir / 'COF.inpcrd').write_text('model\n')
            (workdir / 'tleap.log').write_text('Exiting LEaP: Errors = 0; Warnings = 0; Notes = 0.\n')
        else:
            raise AssertionError(command)

    def export(self, prmtop, inpcrd, out):
        out.mkdir(parents=True, exist_ok=True)
        (out / 'input.prm').write_text('model\n')
        (out / 'COF.psf').write_text('model\n')
        return out / 'COF.psf', out / 'input.prm', None


def prepare(tmp_path, monkeypatch, tools=None, **kw):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    for prog in ('antechamber', 'parmchk2', 'tleap'):
        (bindir / prog).write_text('#!/bin/sh\nexit 1\n')
        (bindir / prog).chmod(0o755)
    monkeypatch.setenv('PATH', f'{bindir}:/usr/bin:/bin')
    tools = tools or Tools()
    out = tmp_path / 'run'
    with patch.object(fp, '_run', side_effect=tools.run), \
            patch.object(fp, '_export', side_effect=tools.export):
        manifest = fp.prepare_framework(chain_xyz(tmp_path), out, supercell=(1,), cutoff=10., seed=7, **kw)
    return manifest, out, tools


def test_prepare_writes_validated_inputs(tmp_path, monkeypatch):
    m, out, tools = prepare(tmp_path, monkeypatch)
    assert m['kind'] == 'framework' and m['checks']['type_pairs'] == 'pass'
    assert m['checks']['bond_length_warnings'] == []
    for name in ('input.pdb', 'card.inpt', 'velocity_MM.inpt', 'forcefield/input.prm', 'preparation.json'):
        assert (out / name).is_file(), name
    assert 'read_velocities = true' in (out / 'card.inpt').read_text()
    assert abs(m['net_charge']) < 1e-9
    assert [c[0] for c in tools.calls][-2:] == ['parmchk2', 'tleap']
