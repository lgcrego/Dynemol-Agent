"""prepare-framework end to end with model AmberTools (and, later, a model Dynemol)."""
import json
import math
from unittest.mock import patch

import numpy as np
import pytest

from dynemol_agent import framework as F
from dynemol_agent import framework_prepare as fp
from dynemol_agent.errors import AgentError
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

    antechamber: C -0.1 + charge_shift + kappa * (rms carbon z about its mean), H 0.15,
    the two caps (chain ends) take up the excess; from call retype_after + 1 on, carbons are typed cp;
    tleap: a prmtop whose r0 is each bond's length in periodic.mol2.
    """

    def __init__(self, charge_shift=0., kappa=2.0, retype_after=None):
        self.calls, self.charge_shift, self.kappa, self.retype_after = [], charge_shift, kappa, retype_after

    def am1bcc(self, workdir, frag):
        self.calls.append(('am1bcc', workdir.name, []))
        el, xyz = frag['el'], np.asarray(frag['xyz'])
        z = np.array([p[2] for p, e in zip(xyz, el) if e == 'C'])
        pucker = float(np.sqrt(np.mean((z - z.mean()) ** 2)))      # charges follow the geometry
        q = np.array([0.15 if e == 'H' else -0.1 + self.charge_shift + self.kappa * pucker for e in el])
        hs = [i for i, e in enumerate(el) if e == 'H']
        caps = sorted(hs, key=lambda i: -np.linalg.norm(xyz[i] - xyz.mean(axis=0)))[:2]  # chain ends
        q[caps] -= q.sum() / 2                    # the caps take up the excess: fragment neutral
        n = sum(c[0] == 'am1bcc' for c in self.calls)
        retype = self.retype_after is not None and n > self.retype_after
        types = ['ha' if e == 'H' else ('cp' if retype else 'ca') for e in el]
        F.write_mol2(workdir / 'fragment_bcc.mol2', 'T', 'FRG', el, xyz, types, q, frag['bonds'])

    def run(self, command, workdir, log):
        self.calls.append((command[0], workdir.name, list(command)))
        if False:
            pass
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
    for prog in ('antechamber', 'am1bcc', 'atomtype', 'parmchk2', 'tleap'):
        (bindir / prog).write_text('#!/bin/sh\nexit 1\n')
        (bindir / prog).chmod(0o755)
    monkeypatch.setenv('PATH', f'{bindir}:/usr/bin:/bin')
    tools = tools or Tools()
    out = tmp_path / 'run'
    with patch.object(fp, '_run', side_effect=tools.run), \
            patch.object(fp, 'am1bcc_charges', side_effect=tools.am1bcc), \
            patch.object(fp, '_export', side_effect=tools.export):
        manifest = fp.prepare_framework(chain_xyz(tmp_path), out, supercell=(1,), cutoff=10., seed=7, **kw)
    return manifest, out, tools


def test_prepare_writes_validated_inputs(tmp_path, monkeypatch):
    m, out, tools = prepare(tmp_path, monkeypatch, recharge=0)
    assert m['kind'] == 'framework' and m['checks']['type_pairs'] == 'pass'
    assert m['checks']['bond_length_warnings'] == []
    for name in ('input.pdb', 'card.inpt', 'velocity_MM.inpt', 'forcefield/input.prm', 'preparation.json'):
        assert (out / name).is_file(), name
    assert 'read_velocities = true' in (out / 'card.inpt').read_text()
    assert abs(m['net_charge']) < 1e-9
    assert [c[0] for c in tools.calls][-2:] == ['parmchk2', 'tleap']


class Dynemol:
    """Model 0 K annealing: each chunk moves every atom `rate` of the way to a
    target (the pass input with carbons lifted alternately by +-lift in z), with
    E pot = scale * sum |r - target|^2. Writes nuclear_dyn.dat and frames.pdb."""

    def __init__(self, lift=0.05, rate=0.9, scale=1.0):
        self.lift, self.rate, self.scale, self.target, self.runs = lift, rate, scale, None, []

    def _read(self, path):
        lines = [l for l in open(path) if l.startswith('ATOM')]
        return lines, np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])

    def run(self, path, launcher=None):
        import struct
        self.runs.append(path.name)
        lines, xyz = self._read(path / 'input.pdb')
        binary = path / 'sandbox.trunk' / 'coords.inpt'
        if binary.is_file():                      # a continuation starts from the exact coordinates
            raw = binary.read_bytes()
            rec = struct.Struct('<ii3s2s2s3d')
            xyz = np.array([rec.unpack_from(raw, 44 + k * rec.size)[5:] for k in range(len(lines))])
        cryst = next(l for l in open(path / 'input.pdb') if l.startswith('CRYST1'))
        box = np.array([float(cryst[6:15]), float(cryst[15:24]), float(cryst[24:33])])
        if self.target is None:                   # from the undisplaced structure of the pass
            carbons = [k for k, l in enumerate(lines) if l[76:78].strip() == 'C']
            self.target = self._read(path.parent / 'input.pdb')[1]
            for n, k in enumerate(carbons):
                self.target[k, 2] += self.lift * (-1) ** n

        def delta(x):
            d = x - self.target
            return d - box * np.round(d / box)

        card = (path / 'card.inpt').read_text()
        steps = int(card.split('n_t =')[1].split()[0])
        rows, x = [], xyz.copy()
        for k, step in enumerate(range(0, steps + 1, 100)):
            f = 1 - (1 - self.rate) ** (step / steps)
            x = xyz - f * delta(xyz)
            e = self.scale * float((delta(x) ** 2).sum())
            rows.append(f'{step} 0.0 0.0 {e:.10f} {e:.10f}\n')
        (path / 'ancillary.trunk').mkdir(exist_ok=True)
        (path / 'ancillary.trunk' / 'nuclear_dyn.dat').write_text(''.join(rows))
        atoms = ''.join(l[:30] + f'{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}' + l[54:] for l, p in zip(lines, x))
        (path / 'frames.pdb').write_text(f'model trajectory\nTITLE     t= {steps * 0.0005:.6f}\n{cryst}MODEL        1\n'
                                         f'{atoms}MASTER\nEND\n')
        (path / 'velocity_MM.out').write_text(''.join('0.0 0.0 0.0\n' for _ in lines))
        rec = struct.Struct('<ii3s2s2s3d')
        (path / 'sandbox.trunk').mkdir(exist_ok=True)
        (path / 'sandbox.trunk' / 'coords.out').write_bytes(
            struct.pack('<8siii3d', b'DYNCOORD', 1, len(lines), steps, *box)
            + b''.join(rec.pack(k + 1, 1, b'COF', b'C ', b'  ', *p) for k, p in enumerate(x)))

    def check(self, path, **kw):
        from dynemol_agent.run_validation import RunResult
        return RunResult()


def prepare_annealed(tmp_path, monkeypatch, dyn=None, **kw):
    dyn = dyn or Dynemol()
    tools = Tools()
    launcher = tmp_path / 'launcher.sh'
    launcher.write_text('#!/bin/sh\n')
    launcher.chmod(0o755)
    with patch('dynemol_agent.dynemol.run', side_effect=dyn.run), \
            patch('dynemol_agent.run_validation.check_run', side_effect=dyn.check):
        m, out, tools = prepare(tmp_path, monkeypatch, tools, launcher=launcher, **kw)
    return m, out, tools, dyn


def test_anneal_relaxes_the_framework_and_recharges_at_the_relaxed_geometry(tmp_path, monkeypatch, capsys):
    m, out, tools, dyn = prepare_annealed(tmp_path, monkeypatch)
    a = m['annealing'][0]
    assert a['converged'] and len(a['chunks']) >= 2 and a['energy_change_eV_per_atom'] < 0
    assert dyn.runs[:2] == ['chunk_01', 'chunk_02']
    # the first chunk starts from the structure displaced at random, about 0.02 A per component
    start, plain = F.read_pdb(out / 'anneal_01' / 'start.pdb'), F.read_pdb(out / 'anneal_01' / 'input.pdb')
    d = start.xyz - plain.xyz
    assert 0.01 < d.std() < 0.03 and np.allclose(d.mean(axis=0), 0, atol=2e-3)
    assert 0.025 < a['displacement_rms_A'] < 0.045
    # later chunks continue exactly: each starts where the previous one ended (no restart jump)
    for prev, nxt in zip(a['chunks'], a['chunks'][1:]):
        assert abs(nxt['potential_start_eV'] - prev['potential_end_eV']) < 1e-9
    assert (out / 'anneal_01' / 'chunk_02' / 'sandbox.trunk' / 'coords.inpt').is_file()
    # strong friction in the first chunk, weaker afterwards
    cards = [(out / 'anneal_01' / c['chunk'] / 'card.inpt').read_text() for c in a['chunks'][:2]]
    assert 'thermal_relaxation_time = 0.1' in cards[0] and 'thermal_relaxation_time = 0.5' in cards[1]
    assert [c['thermostat_ps'] for c in a['chunks'][:2]] == [0.1, 0.5]
    anneal_card = (out / 'anneal_01' / 'card.inpt').read_text()
    assert 'temperature = 0\n' in anneal_card and 'read_velocities = false' in anneal_card
    assert 'read_velocities = true' in (out / 'card.inpt').read_text()
    # the final structure is the relaxed one: carbons lifted by about +-0.05 A
    final = F.read_pdb(out / 'input.pdb')
    z = final.xyz[[i for i, e in enumerate(final.el) if e == 'C'], 2]
    assert np.allclose(np.abs(z - np.median(z)), 0.05, atol=0.006)
    assert [c[1] for c in tools.calls if c[0] == 'am1bcc'][-1] == 'recharge_01'
    r = m['recharge']['passes'][0]
    assert r['pass'] == 1 and r['max_charge_change_e'] > 1e-3 and r['largest_torsion_change_deg'] > 1
    assert m['geometry'].startswith('relaxed') and 'amber/recharge_01/COF.prmtop' in m['files']
    assert abs(m['net_charge']) < 1e-9 and m['checks']['bond_length_warnings'] == []
    g = m['geometry_change']
    assert 0 < g['rms_A'] < fp.INPUT_RELAX_NOTE_A and g['max_A'] >= g['rms_A']
    assert 'input geometry: heavy-atom bonds changed by rms' in capsys.readouterr().out
    assert not any('may not be relaxed' in n for n in m['charge_transfer'])


def test_large_changes_suggest_another_recharge_and_flag_the_input(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, 'RECHARGE_SUGGEST_E', 1e-4)
    monkeypatch.setattr(fp, 'INPUT_RELAX_NOTE_A', 1e-5)
    m, out, tools, dyn = prepare_annealed(tmp_path, monkeypatch)
    notes = m['charge_transfer']
    assert any('consider --recharge 2' in n for n in notes)
    assert any('the input may not be relaxed' in n for n in notes)
    assert m['recharge']['suggest_another_above_e'] == 1e-4


def test_recharge_iterates_until_the_charges_stop_changing(tmp_path, monkeypatch):
    m, out, tools, dyn = prepare_annealed(tmp_path, monkeypatch, recharge=4)
    passes = m['recharge']['passes']
    assert len(passes) == 2                                   # the second pass changes nothing: stop
    assert passes[1]['max_charge_change_e'] < fp.RECHARGE_LIMIT_E <= passes[0]['max_charge_change_e']
    assert (out / 'anneal_02').is_dir() and not (out / 'anneal_03').exists()


def test_unconverged_annealing_warns_and_continues(tmp_path, monkeypatch):
    settings = fp.AnnealSettings(max_chunks=2)
    m, out, tools, dyn = prepare_annealed(tmp_path, monkeypatch, Dynemol(rate=0.2), anneal_settings=settings)
    assert not m['annealing'][0]['converged'] and len(m['annealing'][0]['chunks']) == 2
    assert any('annealing pass 1 stopped' in n for n in m['charge_transfer'])


def test_changed_types_after_relaxing_stop_the_preparation(tmp_path, monkeypatch):
    from dynemol_agent.errors import AgentError
    tools = Tools(retype_after=1)
    launcher = tmp_path / 'launcher.sh'
    launcher.write_text('#!/bin/sh\n')
    dyn = Dynemol()
    with patch('dynemol_agent.dynemol.run', side_effect=dyn.run), \
            patch('dynemol_agent.run_validation.check_run', side_effect=dyn.check), \
            pytest.raises(AgentError, match='types changed'):
        prepare(tmp_path, monkeypatch, tools, launcher=launcher)


def test_recharge_needs_a_launcher(tmp_path, monkeypatch):
    from dynemol_agent.errors import AgentError
    monkeypatch.delenv('DYNEMOL_AGENT_LAUNCHER', raising=False)
    with pytest.raises(AgentError, match='launcher'):
        prepare(tmp_path, monkeypatch)


def test_annealing_stops_when_the_local_geometry_has_settled(tmp_path, monkeypatch):
    settings = fp.AnnealSettings(tolerance_eV_per_atom=1e-15)    # the energy rule cannot stop it
    m, out, tools, dyn = prepare_annealed(tmp_path, monkeypatch, Dynemol(rate=0.99), anneal_settings=settings)
    a = m['annealing'][0]
    assert a['converged'] and a['stopped_by'] == 'local geometry' and len(a['chunks']) < settings.max_chunks
    last = a['chunks'][-1]['local_change']
    assert last['bond_A'] < settings.settled_bond_A and last['torsion_deg'] < settings.settled_torsion_deg


def test_boron_stops_at_the_input_with_a_note():
    from dynemol_agent.errors import AgentError
    with pytest.raises(AgentError, match='boron') as exc:
        fp.check_elements(['C', 'H', 'O', 'B', 'B'])
    assert exc.value.stage == 'input' and 'GAFF2 has no boron atom type' in exc.value.fix
    with pytest.raises(AgentError, match='Si'):
        fp.check_elements(['C', 'H', 'Si'])
    fp.check_elements(['C', 'H', 'N', 'O', 'S', 'F', 'Cl'])        # supported: no error


def test_leap_errors_show_the_reason():
    """LEaP 24 prints 'Error!' and the reason on the next line (as in a DhaTph-COF run)."""
    log = ('/x/bin/teLeap: Error!\nCould not find angle parameter for atom types: nc - cd - ce\n'
           '        for atom N00C at position -16.568800, 14.160000, -0.000000,\n'
           '/x/bin/teLeap: Error!\nCould not find angle parameter for atom types: nc - cd - ce\n'
           '/x/bin/teLeap: Error!\n ** No torsion terms for atom types: na-cc-ce-cc\n'
           'Exiting LEaP: Errors = 3; Warnings = 0;')
    assert fp.leap_errors(log) == ['Could not find angle parameter for atom types: nc - cd - ce',
                                   '** No torsion terms for atom types: na-cc-ce-cc']


def test_leap_failure_on_missing_parameters_names_the_cause(tmp_path, monkeypatch):
    from pathlib import Path
    cell = F.read_cell(Path(__file__).parent / 'fixtures' / 'frameworks' / 'dhatph_monolayer.xyz')
    o, _ = F.to_orthorhombic(cell)
    nb = F.bond_graph(o)
    bonds, n = F.periodic_bonds(nb), len(o.el)
    log = ('teLeap: Error!\nCould not find angle parameter for atom types: nc - cd - ce\n'
           'Exiting LEaP: Errors = 1; Warnings = 0;')
    monkeypatch.setattr(fp, '_run', lambda cmd, work, name: (work / name).write_text(log))
    args = (tmp_path, o, [0] * n, ['c3'] * n, [0.] * n, bonds, 'COF', 'fragment.frcmod')
    with pytest.raises(AgentError) as exc:
        fp.build_topology(*args, uncovered=['angle ce-cd-nc is in the cell but not in the fragment'])
    assert exc.value.stage == 'topology' and list(exc.value.details) == [
        'Could not find angle parameter for atom types: nc - cd - ce']
    assert exc.value.fix.startswith('1 bonded term(s)') and 'larger fragment' in exc.value.fix
    with pytest.raises(AgentError) as exc:
        fp.build_topology(*args)                     # cause unknown: no guess
    assert exc.value.fix is None


def test_cof_parameters_are_on_by_default_and_recorded(tmp_path, monkeypatch):
    """No imines in the model chain: the sets are read, nothing matches, parmchk2's frcmod stays as
    it is; --no-cof-parameters is recorded as off."""
    (tmp_path / 'on').mkdir()
    (tmp_path / 'off').mkdir()
    m, out, _ = prepare(tmp_path / 'on', monkeypatch, recharge=0)
    assert m['cof_parameters'] == dict(applied=True, sets=['azine_pbe0', 'imine_pbe0', 'porphyrin_pbe0'], replaced=[])
    assert m['checks']['paired_type_breaks'] == []
    assert not (out / 'amber' / 'fragment_parmchk2.frcmod').exists()
    m, _, _ = prepare(tmp_path / 'off', monkeypatch, recharge=0, cof_parameters=False)
    assert m['cof_parameters'] == dict(applied=False, sets=[], replaced=[])


def test_expand_cell_is_applied_recorded_and_checked(tmp_path, monkeypatch):
    """--expand-cell scales the box and is recorded; the chain is not a layer, so no layer wave;
    a zero or large percent stops before any work."""
    (tmp_path / 'a').mkdir()
    m0, _, _ = prepare(tmp_path / 'a', monkeypatch, recharge=0)
    (tmp_path / 'b').mkdir()
    m, _, _ = prepare(tmp_path / 'b', monkeypatch, recharge=0, expand_cell=1.)
    assert m['cell_expansion_percent'] == 1. and m0['cell_expansion_percent'] == 0.
    assert abs(m['box_A'][0] / m0['box_A'][0] - 1.01) < 1e-9 and m['conversion'][0].startswith('a and b expanded')
    assert m['layer_wave'] is None and m['source_cell'] == m0['source_cell']
    for bad in (0., 6.):
        with pytest.raises(AgentError, match='--expand-cell'):
            fp.prepare_framework(chain_xyz(tmp_path), tmp_path / f'bad{bad}', expand_cell=bad)


def test_parameter_notes_survive_the_recharge_passes(tmp_path, monkeypatch, capsys):
    """Notes from parameterization (here a paired-type break) stay in the record and the log after
    a recharge pass, which replaces only the charge notes."""
    monkeypatch.setattr(F, 'paired_type_breaks', lambda types, bonds: [(0, 'cc', [(1, 'cd'), (2, 'cd')])])
    note = 'NOTE: GAFF2 paired types give 1 atom(s) two double bonds'
    (tmp_path / 'r0').mkdir()
    m, _, _ = prepare(tmp_path / 'r0', monkeypatch, recharge=0)
    assert any(n.startswith(note) for n in m['charge_transfer'])
    capsys.readouterr()
    (tmp_path / 'r1').mkdir()
    m, _, _, _ = prepare_annealed(tmp_path / 'r1', monkeypatch)
    assert m['recharge']['passes'] and any(n.startswith(note) for n in m['charge_transfer'])
    assert note in capsys.readouterr().out
    assert m['checks']['paired_type_breaks'] == [dict(atom=1, type='cc', double_bonds_to=['2 cd', '3 cd'])]
