"""Periodic framework geometry, fragment cut and charge transfer (numpy only)."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pytest

from dynemol_agent import framework as F
from dynemol_agent.errors import AgentError


def graphene(gamma=120.):
    a = 2.46
    M = F.cell_from_parameters(a, a, 20., 90, 90, gamma)
    fr = np.array([[1/3, 2/3, .5], [2/3, 1/3, .5]]) if gamma == 120. else None
    return F.Cell(['C', 'C'], fr @ M, M)


def polyphenylene():
    """Para-linked benzene chain along x: one ring per cell."""
    r, cc, ch = 1.39, 1.48, 1.09
    a = 2 * r + cc
    el, xyz = [], []
    for k in range(6):
        t = math.radians(60 * k)
        p = np.array([r * math.cos(t), r * math.sin(t), 0.])
        el.append('C'); xyz.append(p)
        if k not in (0, 3):
            el.append('H'); xyz.append(p * (1 + ch / r))
    xyz = np.array(xyz) + [a / 2, 6., 6.]
    return F.Cell(el, xyz, np.diag([a, 12., 12.]))


def test_hexagonal_to_orthorhombic_doubles_atoms_and_keeps_bonds():
    c = graphene()
    o, notes = F.to_orthorhombic(c)
    assert o.n == 4 and o.is_orthorhombic()
    assert np.allclose(np.diag(o.M)[:2], [2.46, 2.46 * math.sqrt(3)])
    with pytest.raises(AgentError, match='too small'):
        F.bond_graph(o)
    big = F.replicate(o, 2, 2)
    nb = F.bond_graph(big)
    assert all(len(x) == 3 for x in nb)
    assert set(F.symmetry_classes(big.el, nb)) == {0}
    assert any('orthorhombic' in n for n in notes)


def test_oblique_cell_is_refused():
    M = F.cell_from_parameters(10., 13., 20., 90, 90, 97.3)
    with pytest.raises(AgentError, match='no orthorhombic'):
        F.to_orthorhombic(F.Cell(['C'], [[0, 0, 10]], M))


def test_replication_for_cutoff():
    c = polyphenylene()
    assert F.replication_for_cutoff(c, 10., (1, 1, 0)) == (5, 2, 1)
    big = F.replicate(c, 2, 1)
    assert big.n == 2 * c.n and np.isclose(big.M[0, 0], 2 * c.M[0, 0])


def test_fused_framework_has_no_cuttable_bond():
    o, _ = F.to_orthorhombic(graphene())
    o = F.replicate(o, 2, 2)
    with pytest.raises(AgentError, match='no cuttable'):
        F.units(o, F.bond_graph(o))


def test_fragment_of_chain_is_capped_closed_shell_and_covers_classes():
    c = F.replicate(polyphenylene(), 3, 1)
    nb = F.bond_graph(c)
    F.check_valence(c, nb)
    cls = F.symmetry_classes(c.el, nb)
    assert len(set(cls)) == 3
    frag = F.cut_fragment(c, nb, cls)
    assert frag['caps'] == 2 and F.electron_count(frag['el']) % 2 == 0
    far = {cls[o] for o, d in zip(frag['origin'], frag['capdist']) if o is not None and d > F.CAP_SHELL}
    assert far == set(cls)
    # every bond in the fragment has a sensible length
    X = frag['xyz']
    assert all(1.0 < np.linalg.norm(X[a] - X[b]) < 1.6 for a, b in frag['bonds'])


def test_transfer_by_class_neutralizes(tmp_path):
    c = F.replicate(polyphenylene(), 3, 1)
    nb = F.bond_graph(c)
    cls = F.symmetry_classes(c.el, nb)
    frag = F.cut_fragment(c, nb, cls)
    q = [0.12 if e == 'H' else -0.1 + 0.001 * d for e, d in zip(frag['el'], frag['capdist'])]
    types = ['ha' if e == 'H' else 'ca' for e in frag['el']]
    path = tmp_path / 'typed.mol2'
    F.write_mol2(path, 'T', 'FRG', frag['el'], frag['xyz'], types, q, frag['bonds'])
    t, charges, notes = F.transfer(c, nb, cls, frag, path)
    assert abs(charges.sum()) < 1e-9
    for k in set(cls):
        assert len({round(x, 5) for x, cc in zip(charges, cls) if cc == k}) == 1
    assert Counter(t) == Counter({'ca': 18, 'ha': 12})


def test_transfer_rejects_reordered_atoms(tmp_path):
    c = F.replicate(polyphenylene(), 3, 1)
    nb = F.bond_graph(c)
    cls = F.symmetry_classes(c.el, nb)
    frag = F.cut_fragment(c, nb, cls)
    el = frag['el'][::-1]
    path = tmp_path / 'typed.mol2'
    F.write_mol2(path, 'T', 'FRG', el, frag['xyz'], el, [0] * len(el), [])
    with pytest.raises(AgentError, match='order'):
        F.transfer(c, nb, cls, frag, path)


def test_cif_symmetry_expansion_and_cp2k_cell(tmp_path):
    cif = tmp_path / 'g.cif'
    cif.write_text("""data_g
_cell_length_a 2.46
_cell_length_b 2.46
_cell_length_c 20.0(1)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-x, -y, -z+1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.33333 0.66667 0.5
""")
    c = F.read_cell(cif)
    assert c.n == 2 and np.isclose(c.lengths_angles()[1][2], 120)
    xyz = tmp_path / 'g.xyz'
    xyz.write_text('2\ngraphene\nT_a 2.46 0 0\nT_b -1.23 2.130422 0\nT_c 0 0 20\n'
                   'C 0 1.42028 10\nC 1.23 0.71014 10\n')
    g = F.read_cell(xyz)
    assert g.n == 2 and np.isclose(g.lengths_angles()[1][2], 120, atol=1e-3)


GOOD = ['T_a 2.46 0 0', 'T_b -1.23 2.130422 0', 'T_c 0 0 20']
ATOMS = ['C 0 1.42028 10', 'C 1.23 0.71014 10']


@pytest.mark.parametrize('lines, message', [
    (['2', 'x'] + ATOMS, 'lines 3-5'),                                     # no cell
    (['2', 'x'] + GOOD[:2] + ATOMS, 'lines 3-5'),                          # T_c missing
    (['2', 'x', GOOD[0], GOOD[2], GOOD[1]] + ATOMS, 'lines 3-5'),          # order
    (['2', 'x'] + ATOMS + GOOD, 'lines 3-5'),                              # cell after atoms
    (['2', 'x', 'A 2.46 0 0', 'B -1.23 2.130422 0', 'C 0 0 20'] + ATOMS, 'lines 3-5'),
    (['2', 'x'] + GOOD + ATOMS[:1], '2 atoms announced'),
    (['2', 'x'] + GOOD + ATOMS + ['C 0 0 0'], '2 atoms announced'),
    (['2', 'x', 'T_a 2.46 0 0', 'T_b 4.92 0 0', 'T_c 0 0 20'] + ATOMS, 'dependent'),
])
def test_xyz_cell_errors(tmp_path, lines, message):
    xyz = tmp_path / 'g.xyz'
    xyz.write_text('\n'.join(lines) + '\n')
    with pytest.raises(AgentError, match=message):
        F.read_cell(xyz)


def test_pdb_without_cryst1_or_elements(tmp_path):
    pdb = tmp_path / 'a.pdb'
    pdb.write_text('HETATM    1 C1   COF     1       0.000   0.000   0.000  1.00  0.00           C\n')
    with pytest.raises(AgentError, match='CRYST1'):
        F.read_cell(pdb)
    pdb.write_text('CRYST1   10.000   10.000   20.000  90.00  90.00  90.00 P 1           1\n'
                   'HETATM    1 C1   COF     1       0.000   0.000   0.000  1.00  0.00\n')
    with pytest.raises(AgentError, match='element'):
        F.read_cell(pdb)


def test_duplicate_atoms_are_refused(tmp_path):
    xyz = tmp_path / 'd.xyz'
    xyz.write_text('2\n\nT_a 10 0 0\nT_b 0 10 0\nT_c 0 0 20\nC 0 0 10\nC 10.2 0 10\n')
    with pytest.raises(AgentError, match='closer than'):
        F.read_cell(xyz)


def test_cif_partial_occupancy_is_refused(tmp_path):
    cif = tmp_path / 'p.cif'
    cif.write_text("""data_p
_cell_length_a 10
_cell_length_b 10
_cell_length_c 20
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
C1 C 0.1 0.1 0.5 1.0
C2 C 0.3 0.1 0.5 0.5
""")
    with pytest.raises(AgentError, match='partial occupancy'):
        F.read_cell(cif)


@pytest.mark.parametrize('a, b, gamma, det, short', [
    (10., 14., 90., 1, 10.),            # rectangular: kept
    (10., 10., 120., 2, 10.),           # hexagonal: a x (a + 2b)
    (10., 10., 70., 2, None),           # centred rectangular: a + b, a - b
    (10., 10., 60., 2, 10.),
])
def test_smallest_orthorhombic(a, b, gamma, det, short):
    M = F.cell_from_parameters(a, b, 20., 90, 90, gamma)
    T = F.smallest_orthorhombic(M)
    assert int(round(np.linalg.det(T))) == det
    v = T @ M
    assert abs(v[0] @ v[1]) < 1e-6 and abs(v[0] @ v[2]) < 1e-6 and abs(v[1] @ v[2]) < 1e-6
    if short:
        assert np.isclose(np.linalg.norm(v[0]), short)       # a is kept when possible
    cell = F.Cell(['C'], [[0.3 * a, 0.2 * b, 10.]], M)
    o, _ = F.to_orthorhombic(cell)
    assert o.n == det and o.is_orthorhombic()


@pytest.mark.parametrize('shift, layers', [(0.5, 2), (1 / 3, 3)])
def test_slipped_stacking_gives_a_multilayer_cell(shift, layers):
    M = np.array([[10., 0, 0], [0, 12., 0], [10. * shift, 0, 3.5]])
    T = F.smallest_orthorhombic(M)
    assert int(round(np.linalg.det(T))) == layers
    o, notes = F.to_orthorhombic(F.Cell(['C'], [[1., 1., 1.]], M))
    assert o.n == layers and np.isclose(o.M[2, 2], 3.5 * layers)


def test_incommensurate_stacking_is_refused():
    M = np.array([[10., 0, 0], [0, 12., 0], [1.37, 0, 3.5]])
    assert F.smallest_orthorhombic(M) is None


def test_oblique_lattice_has_no_orthorhombic_cell():
    M = F.cell_from_parameters(10., 13., 20., 90, 90, 97.3)
    assert F.smallest_orthorhombic(M) is None


def test_periodicity_from_the_cell():
    chain = F.replicate(polyphenylene(), 3, 1)          # bonds along x; 12 A box in y and z
    flags, notes = F.periodicity(chain)
    assert flags == (1, 1, 1)                            # gaps in y, z ~10 A <= 12 A: images interact
    wide = F.Cell(chain.el, chain.xyz, np.diag([chain.M[0, 0], 30., 30.]))
    flags, notes = F.periodicity(wide)
    assert flags == (1, 0, 0) and 'bonds cross' in notes[0] and 'vacuum gap' in notes[2]
    stack = F.Cell(chain.el, chain.xyz[:, :] * [1, 1, 0] + [0, 0, 1.], np.diag([chain.M[0, 0], 30., 3.5]))
    flags, _ = F.periodicity(stack)                     # stacking repeat 3.5 A: periodic in z
    assert flags[0] == 1 and flags[2] == 1


def box(lx, ly, lz=30.):
    return F.Cell(['C'], [[1, 1, 1]], np.diag([lx, ly, lz]))


@pytest.mark.parametrize('cell, periodic, kw, reps, cutoff, damping', [
    ((22.589, 39.084), (1, 1, 0), {}, (1, 1, 1), 11.2, 0.268),          # monolayer: 144 atoms
    ((30.0, 30.0), (1, 1, 0), {}, (1, 1, 1), 12.0, 0.25),
    ((15.0, 26.0), (1, 1, 0), {}, (2, 1, 1), 12.0, 0.25),               # replication unavoidable
    ((22.589, 39.084, 3.5), (1, 1, 1), {}, (1, 1, 6), 10.4, 0.288),     # AA stack: 6 layers, 10.4 A
    ((22.589, 39.084), (1, 1, 0), {'cutoff': 12.}, (2, 1, 1), 12.0, 0.25),
    ((22.589, 39.084), (1, 1, 0), {'damping': 0.3}, (1, 1, 1), 11.2, 0.3),
    ((15.0, 26.0), (1, 1, 0), {'supercell': (2, 1)}, (2, 1, 1), 12.0, 0.25),
])
def test_electrostatics_plan(cell, periodic, kw, reps, cutoff, damping):
    r, c, d, notes = F.electrostatics_plan(box(*cell), periodic=periodic, **kw)
    assert r == reps and np.isclose(c, cutoff) and np.isclose(d, damping)


def test_maxwell_boltzmann_velocities():
    el = ['C'] * 60 + ['H'] * 30 + ['N'] * 10
    v = F.maxwell_boltzmann(el, 300., seed=7)
    from dynemol_agent.framework_prepare import MASS
    m = np.array([MASS[e] for e in el]) * F.AMU
    assert np.allclose((m[:, None] * v).sum(axis=0), 0, atol=1e-30)
    T = (m[:, None] * v ** 2).sum() / ((3 * len(el) - 3) * F.KB)
    assert np.isclose(T, 300.)
    assert np.allclose(v, F.maxwell_boltzmann(el, 300., seed=7))
    assert not np.allclose(v, F.maxwell_boltzmann(el, 300., seed=8))


def test_supercell_below_floor_is_refused():
    with pytest.raises(AgentError, match='floor'):
        F.electrostatics_plan(box(15.0, 26.0), supercell=(1, 1))


def test_centre_on_node_follows_dynemol_convention():
    c = F.replicate(polyphenylene(), 3, 2)
    nb0 = F.bond_graph(c)
    o, note = F.centre_on_node(c, periodic=(1, 1, 0))
    L = np.diag(o.M)
    assert np.all(o.xyz[:, :2] >= -L[:2] / 2 - 1e-9) and np.all(o.xyz[:, :2] < L[:2] / 2)
    assert np.isclose(o.xyz[:, 2].max() + o.xyz[:, 2].min(), 0)
    nb = F.bond_graph(o)
    assert len(F.periodic_bonds(nb)) == len(F.periodic_bonds(nb0))
    assert F.symmetry_classes(o.el, nb) == F.symmetry_classes(c.el, nb0)
    unit, shift, _, rings = F.units(o, nb)
    ring = [i for i in range(o.n) if unit[i] == unit[0]]
    centre = np.mean([o.xyz[i] + np.array(shift[i]) @ o.M for i in ring], axis=0)
    assert np.allclose(centre[:2], 0, atol=1e-9)      # the seed node (unit of atom 0 here)


def test_converted_cell_is_kept_only_on_failure(tmp_path, monkeypatch):
    from dynemol_agent.framework_prepare import prepare_framework
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    for prog in ('antechamber', 'am1bcc', 'atomtype', 'parmchk2', 'tleap'):
        exe = bindir / prog
        exe.write_text('#!/bin/sh\nexit 1\n')
        exe.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bindir}:/usr/bin:/bin')
    c = F.replicate(polyphenylene(), 6, 1)
    c = F.Cell(c.el, c.xyz, np.diag([c.M[0, 0], 30., 30.]))      # a chain: periodic along x only
    xyz = tmp_path / 'chain.xyz'
    xyz.write_text(f'{c.n}\nchain\n' + ''.join(f'T_{k} {v[0]} {v[1]} {v[2]}\n' for k, v in zip('abc', c.M))
                   + ''.join(f'{e} {p[0]} {p[1]} {p[2]}\n' for e, p in zip(c.el, c.xyz)))
    out = tmp_path / 'run'
    with pytest.raises(AgentError) as info:
        prepare_framework(xyz, out, supercell=(1,), cutoff=10., recharge=0)
    assert (out / 'framework_cell.pdb').is_file()
    assert 'framework_cell.pdb' in str(info.value)


def test_framework_inputs_pass_card_validation(tmp_path):
    from dynemol_agent.framework_prepare import write_dynemol_pdb, write_framework_card, write_velocities
    from dynemol_agent.card_validation import validate_card
    c = F.replicate(polyphenylene(), 6, 3)
    write_dynemol_pdb(tmp_path / 'input.pdb', c, ['CA' if e == 'C' else 'HA' for e in c.el], 'COF')
    write_framework_card(tmp_path / 'card.inpt', 'COF', c.n, 300., 12., 0.25, (1, 1, 0))
    write_velocities(tmp_path / 'velocity_MM.inpt', F.maxwell_boltzmann(c.el, 300., 1))
    files = (tmp_path / 'card.inpt', tmp_path / 'input.pdb', tmp_path / 'velocity_MM.inpt')
    result = validate_card(*files, system_kind='framework')
    assert result.ok, result.errors
    assert not any('One molecule' in w for w in result.warnings)
    assert any('One molecule' in w for w in validate_card(*files, system_kind='periodic').warnings)
    card = (tmp_path / 'card.inpt').read_text()
    assert 'pressure_relaxation_time' not in card and 'read_velocities = true' in card


# ------------------------------------------------------------- consistency checks
def chain_fragment(tmp_path, frag_types):
    c = F.replicate(polyphenylene(), 3, 1)
    nb = F.bond_graph(c)
    cls = F.symmetry_classes(c.el, nb)
    frag = F.cut_fragment(c, nb, cls)
    path = tmp_path / 'typed.mol2'
    F.write_mol2(path, 'T', 'FRG', frag['el'], frag['xyz'], frag_types(frag), [0.] * len(frag['el']),
                 frag['bonds'])
    return c, nb, cls, frag, path


def test_type_pairs_pass_when_the_cell_matches_the_fragment(tmp_path):
    c, nb, cls, frag, path = chain_fragment(tmp_path, lambda f: ['ha' if e == 'H' else 'ca' for e in f['el']])
    types = ['ha' if e == 'H' else 'ca' for e in c.el]
    assert F.type_pair_check(cls, types, F.periodic_bonds(nb), frag, path) == []


def test_type_pairs_catch_a_pair_the_fragment_never_shows(tmp_path):
    c, nb, cls, frag, path = chain_fragment(tmp_path, lambda f: ['ha' if e == 'H' else 'ca' for e in f['el']])
    types = ['ha' if e == 'H' else 'ca' for e in c.el]
    types[[i for i, e in enumerate(c.el) if e == 'C'][0]] = 'cc'      # one carbon typed differently
    problems = F.type_pair_check(cls, types, F.periodic_bonds(nb), frag, path)
    assert problems and all('never occur' in p for p in problems)


def write_prmtop(path, types, bonds, k, r0, angles=(), dihedrals=()):
    def section(name, fmt, values, per, width):
        lines = [''.join(f'{v:>{width}}' if fmt != 'a' else f'{v:<{width}}' for v in values[i:i + per])
                 for i in range(0, max(len(values), 1), per)] or ['']
        code = {'a': f'{per}a{width}', 'i': f'{per}I{width}', 'e': f'{per}E{width}.8'}[fmt]
        return f'%FLAG {name:<74}\n%FORMAT({code})\n' + '\n'.join(lines) + '\n'
    flat = lambda rows: [x for r in rows for x in r]
    hb = [(3*i, 3*j, t+1) for i, j, t in bonds if 'h' in (types[i][0], types[j][0])]
    nh = [(3*i, 3*j, t+1) for i, j, t in bonds if 'h' not in (types[i][0], types[j][0])]
    ang = [(3*i, 3*j, 3*m, 1) for i, j, m in angles]
    dih = [(3*i, 3*j, 3*m, 3*n, 1) for i, j, m, n in dihedrals]
    path.write_text('%VERSION test\n' + section('AMBER_ATOM_TYPE', 'a', types, 20, 4)
                    + section('BOND_FORCE_CONSTANT', 'e', [f'{x:.8E}' for x in k], 5, 16)
                    + section('BOND_EQUIL_VALUE', 'e', [f'{x:.8E}' for x in r0], 5, 16)
                    + section('BONDS_INC_HYDROGEN', 'i', flat(hb), 10, 8)
                    + section('BONDS_WITHOUT_HYDROGEN', 'i', flat(nh), 10, 8)
                    + section('ANGLES_INC_HYDROGEN', 'i', [], 10, 8)
                    + section('ANGLES_WITHOUT_HYDROGEN', 'i', flat(ang), 10, 8)
                    + section('DIHEDRALS_INC_HYDROGEN', 'i', [], 10, 8)
                    + section('DIHEDRALS_WITHOUT_HYDROGEN', 'i', flat(dih), 10, 8))


def test_bond_length_check_and_used_terms(tmp_path):
    cell = F.Cell(['C', 'C', 'C', 'H'], [[1, 1, 1], [2.4, 1, 1], [3.7, 1, 1], [3.7, 2.09, 1]], np.diag([20., 20, 20]))
    top = tmp_path / 'x.prmtop'
    write_prmtop(top, ['ca', 'cf', 'ne', 'h4'], [(0, 1, 0), (1, 2, 1), (2, 3, 2)],
                 k=[350., 450., 340.], r0=[1.40, 1.30, 1.09], angles=[(0, 1, 2)], dihedrals=[(0, 1, 2, 3)])
    rows, warnings = F.bond_length_check(top, cell, [0, 1, 2, 3])
    assert {r['bond']: round(r['r0_minus_reference_A'], 3) for r in rows} == \
        {'ca-cf': 0.0, 'cf-ne': 0.0, 'ne-h4': 0.0}          # ordered by class
    assert warnings == []
    rows, warnings = F.bond_length_check(top, F.Cell(cell.el, cell.xyz + [[0, 0, 0], [0, 0, 0], [0.1, 0, 0], [0.1, 0, 0]],
                                                     cell.M), [0, 1, 2, 3])
    assert len(warnings) == 1 and 'cf-ne' in warnings[0]
    used = F.read_prmtop(top)['terms']
    assert F.term_used('ca-cf-ne-h4', 'DIHE', used) and F.term_used('h4-ne-cf-ca', 'DIHE', used)
    assert not F.term_used('ca-ca-cf-ne', 'DIHE', used)


def test_frcmod_penalties():
    text = '''Remark
DIHE
ca-ca-cf-ne   4    4.000       180.000          -2.000      same as ca-ce-ce-n2
ca-ca-cf-ne   1    0.820       180.000           1.000      same as ca-ce-ce-n2, penalty score=936.0
h4-cf-ne-ne   2    1.600       180.000           2.000      same as X -cf-nf-X , penalty score=138.0
ca-ca-ca-ha   2    1.600       180.000           2.000      same as X -ca-ca-X , penalty score= 40.0

IMPROPER
cp-nb-cp-nb         1.1          180.0         2.0          Same as ca-n2-ca-n2, penalty score=331.5)
'''
    p = F.frcmod_penalties(text)
    assert [(r['section'], r['term'], r['penalty']) for r in p] == [
        ('DIHE', 'ca-ca-cf-ne', 936.), ('IMPROPER', 'cp-nb-cp-nb', 331.5), ('DIHE', 'h4-cf-ne-ne', 138.)]
    assert p[0]['source'] == 'ca-ce-ce-n2'


# ------------------------------------------------------------ charge convergence
def converge(tmp_path, amplitude, limit=1e-3, decay=1.5):
    """fragment_charges on a ring-only chain with a model antechamber: charges
    perturbed near the caps by amplitude * exp(-d/decay), fragment neutral."""
    from unittest.mock import patch
    from dynemol_agent import framework_prepare as fp
    c = F.replicate(polyphenylene(), 40, 1)
    nb = F.bond_graph(c)
    cls = F.symmetry_classes(c.el, nb)
    cut, calls = F.cut_fragment, []

    def record(*a, **k):
        frag = cut(*a, **k)
        calls.append(frag)
        return frag

    def am1bcc(workdir, frag):
        assert calls[-1] is frag
        base = {'C': -0.1, 'H': 0.15}                 # C6H4 unit neutral
        q = np.array([base[e] + (amplitude*np.exp(-d/decay) if e == 'C' else 0.)
                      for e, d in zip(frag['el'], frag['capdist'])])
        caps = [i for i, o in enumerate(frag['origin']) if o is None]
        q[caps] -= q.sum()/len(caps)                  # the caps take up the excess: fragment neutral
        types = ['ha' if e == 'H' else 'ca' for e in frag['el']]
        F.write_mol2(workdir/'fragment_bcc.mol2', 'T', 'FRG', frag['el'], frag['xyz'], types, q, frag['bonds'])
    amber = tmp_path/'amber'
    amber.mkdir()
    with patch.object(F, 'cut_fragment', side_effect=record), patch.object(fp, 'am1bcc_charges', side_effect=am1bcc):
        chosen, levels = fp.fragment_charges(c, nb, cls, amber, limit=limit)
    return chosen, levels, amber


def test_charges_converge_at_the_first_level_when_the_caps_do_not_matter(tmp_path):
    chosen, levels, amber = converge(tmp_path, amplitude=0.)
    assert len(levels) == 1 and chosen['shell'] == F.CAP_SHELL and chosen['levels'][0]['converged']
    assert (amber/'fragment_bcc.mol2').is_file() and (amber/'fragment_01').is_dir()
    assert json.loads((amber/'fragment.json').read_text())['cap_shell'] == F.CAP_SHELL


def test_charges_deepen_and_grow_until_the_residual_is_small(tmp_path):
    chosen, levels, amber = converge(tmp_path, amplitude=0.2)
    res = [abs(lv['residual_e_per_atom']) for lv in chosen['levels']]
    assert res[0] > 1e-3 and chosen['levels'][-1]['converged'] and chosen is levels[-1]
    assert len({lv['fragment'] for lv in chosen['levels']}) >= 2          # a larger fragment was charged
    assert sorted(p.name for p in amber.glob('fragment_*') if p.is_dir())[0] == 'fragment_01'


def test_unconverged_charges_take_the_best_level_and_warn(tmp_path):
    chosen, levels, amber = converge(tmp_path, amplitude=0.2, limit=1e-12)
    best = min(abs(lv['residual_e_per_atom']) for lv in levels)
    assert abs(chosen['residual_e_per_atom']) == best
    assert any(n.startswith('WARNING: charges not converged') for n in chosen['notes'])


def test_fragment_grows_when_deeper_shells_on_it_do_not_converge(tmp_path):
    # long-reaching cap perturbation: the second fragment supports shells 5-8 but
    # never converges on them; a third fragment must be charged
    chosen, levels, amber = converge(tmp_path, amplitude=0.2, decay=2.5)
    assert chosen['levels'][-1]['converged']
    assert len({lv['fragment'] for lv in chosen['levels']}) >= 3
    assert all(a['residual_e_per_atom'] >= b['residual_e_per_atom'] - 1e-12
               for a, b in zip(chosen['levels'], chosen['levels'][1:]))


# ------------------------------------------------------------ relaxed geometry
def test_follow_keeps_the_image_convention_and_fold_wraps():
    c = F.replicate(polyphenylene(), 6, 1)
    L = c.M[0, 0]
    moved = c.xyz + [0.01, 0, 0]
    moved[0, 0] += L                           # one atom reported in another image
    f = F.follow(c, moved)
    assert np.allclose(f.xyz, c.xyz + [0.01, 0, 0])
    w = F.fold(F.Cell(c.el, c.xyz + [L / 2, 0, 0], c.M), (1, 0, 0))
    assert (w.xyz[:, 0] >= -L / 2 - 1e-9).all() and (w.xyz[:, 0] < L / 2).all()
    nb = F.bond_graph(c)
    frag0, frag1 = F.cut_fragment(c, nb, F.symmetry_classes(c.el, nb)), \
        F.cut_fragment(f, nb, F.symmetry_classes(c.el, nb))
    assert frag0['origin'] == frag1['origin'] and np.allclose(frag1['xyz'] - frag0['xyz'], [0.01, 0, 0])


def test_torsion_change_sees_a_twist_and_not_a_translation():
    c = F.replicate(polyphenylene(), 6, 1)
    nb = F.bond_graph(c)
    assert F.torsion_change(c, F.Cell(c.el, c.xyz + [0.3, 0.2, 0.1], c.M), nb)[0] < 1e-6
    twisted = c.xyz.copy()
    carbons = [i for i, e in enumerate(c.el) if e == 'C']
    twisted[carbons[1], 2] += 0.3
    angle, quad = F.torsion_change(c, F.Cell(c.el, twisted, c.M), nb)
    assert angle > 5 and carbons[1] in quad


def test_torsion_change_skips_linear_groups_and_ring_tilt_sees_a_rotated_ring():
    # benzonitrile-like: a ring with a C#N on one carbon, in a large box
    r, el, xyz = 1.39, [], []
    for k in range(6):
        t = math.radians(60 * k)
        el.append('C'); xyz.append([r * math.cos(t), r * math.sin(t), 0.])
    el += ['C', 'N']; xyz += [[r + 1.44, 0, 0], [r + 1.44 + 1.16, 0, 0]]
    c = F.Cell(el, np.array(xyz) + 10., np.diag([20., 20., 20.]))
    nb = F.bond_graph(c)
    bent = c.xyz.copy()
    bent[7] += [0, 0.05, 0.05]                     # nitrile N moves a little off the axis
    assert F.torsion_change(c, F.Cell(el, bent, c.M), nb)[0] == 0.   # undefined dihedrals skipped
    assert len(F.small_rings(c, nb)) == 1
    t = math.radians(40)                           # rotate the ring by 40 deg about x
    rot = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    turned = (c.xyz - 10.) @ rot.T + 10.
    angle, ring = F.ring_tilt_change(c, F.Cell(el, turned, c.M), nb)
    assert abs(angle - 40.) < 1e-6 and sorted(ring) == list(range(6))


def test_local_change_ignores_a_gentle_bend_and_sees_a_bond_change():
    c = F.replicate(polyphenylene(), 6, 1)
    nb = F.bond_graph(c)
    L = c.M[0, 0]
    bent = c.xyz.copy()
    bent[:, 2] += 0.5 * np.sin(2 * np.pi * c.xyz[:, 0] / L)      # 0.5 A ripple over the cell
    d = F.local_change(c, F.Cell(c.el, bent, c.M), nb)
    assert d['bond_A'] < 0.02 and d['angle_deg'] < 2 and d['torsion_deg'] < 5
    assert F.local_change(c, F.Cell(c.el, c.xyz + 0.3, c.M), nb)['bond_A'] < 1e-9
    stretched = c.xyz.copy()
    stretched[1] += (stretched[1] - stretched[0]) * 0.02
    assert F.local_change(c, F.Cell(c.el, stretched, c.M), nb)['bond_A'] > 0.02


def test_heavy_bond_change_ignores_rigid_motion_and_hydrogens():
    c = F.replicate(polyphenylene(), 2, 1)
    nb = F.bond_graph(c)
    assert F.heavy_bond_change(c, F.Cell(c.el, c.xyz + 0.4, c.M), nb)['rms_A'] < 1e-9
    h = c.xyz.copy()
    h[[i for i, e in enumerate(c.el) if e == 'H']] += 0.1           # only C-H bonds change
    assert F.heavy_bond_change(c, F.Cell(c.el, h, c.M), nb)['max_A'] < 1e-9
    heavy = [i for i, e in enumerate(c.el) if e != 'H']
    moved = c.xyz.copy()
    moved[heavy[0]] += 0.1 * (moved[heavy[0]] - moved[heavy[1]]) / np.linalg.norm(moved[heavy[0]] - moved[heavy[1]])
    d = F.heavy_bond_change(c, F.Cell(c.el, moved, c.M), nb)
    assert 0.05 < d['max_A'] <= 0.1 + 1e-9 and d['rms_A'] < d['max_A']


# ------------------------------------------------------------ bond types and AM1-BCC
def test_bond_codes_kekule_aromatic_imine_and_nitrile():
    # 4-cyano-benzaldimine-like: ring, C=N-H imine, C#N nitrile, hydrogens
    el = ['C'] * 6 + ['C', 'N', 'H', 'H', 'C', 'N'] + ['H'] * 4
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0),       # ring
             (0, 6), (6, 7), (7, 8), (6, 9),                        # CH=NH
             (3, 10), (10, 11),                                     # C#N
             (1, 12), (2, 13), (4, 14), (5, 15)]
    c = F.bond_codes(el, bonds)
    assert sorted(c[:6]) == [7, 7, 7, 8, 8, 8]                      # aromatic ring
    assert c[7] == 2 and c[6] == 1 and c[11] == 3 and c[10] == 1    # C=N imine, C#N nitrile
    with pytest.raises(ValueError):
        F.bond_codes(['C', 'C', 'H', 'H', 'H'], [(0, 1), (0, 2), (0, 3), (1, 4)])   # a radical
    # the cross-conjugated core of 4pe-1p: a C=C carrying two phenyls on each carbon
    el, bonds = ['C', 'C'], [(0, 1)]
    for root in (0, 0, 1, 1):
        s0 = len(el)
        el += ['C'] * 6
        bonds += [(root, s0)] + [(s0 + k, s0 + (k + 1) % 6) for k in range(6)]
        for k in range(1, 6):
            el.append('H')
            bonds.append((s0 + k, len(el) - 1))
    c = F.bond_codes(el, bonds)
    assert c[0] == 2 and c.count(8) == 12 and c.count(7) == 12       # C=C, four aromatic phenyls


def _ac_line(k, name, xyz, q, t):
    return f'ATOM{k:7d}  {name:<4s}FRG     1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{q:10.6f}{t:>10s}'


@pytest.mark.parametrize('antechamber_valid', [False, True])
def test_am1bcc_chain_keeps_our_bond_types_and_equalizes_equivalent_atoms(tmp_path, antechamber_valid):
    from unittest.mock import patch
    from dynemol_agent import framework_prepare as fp
    c = F.replicate(polyphenylene(), 6, 1)
    nb = F.bond_graph(c)
    frag = F.cut_fragment(c, nb, F.symmetry_classes(c.el, nb), cap_shell=1)
    F.write_mol2(tmp_path / 'fragment.mol2', 'F', 'FRG', frag['el'], frag['xyz'], frag['el'],
                 [0.] * len(frag['el']), frag['bonds'])
    seen = []

    def run(command, work, log):
        seen.append(list(command))
        if command[0] == 'antechamber' and '-fo' in command and command[command.index('-o') + 1] == 'fragment.ac':
            lines = [_ac_line(k + 1, f'{e}{k:03d}', p, 0., e) for k, (e, p) in enumerate(zip(frag['el'], frag['xyz']))]
            ante = ([{7: 8, 8: 7}.get(x, x) for x in F.bond_codes(frag['el'], frag['bonds'])]   # valid, other phase
                    if antechamber_valid else [1] * len(frag['bonds']))                          # impossible
            lines += [f'BOND{k + 1:5d}{a + 1:5d}{b + 1:5d}{c:5d}   X Y'
                      for k, ((a, b), c) in enumerate(zip(frag['bonds'], ante))]
            (work / 'fragment.ac').write_text('\n'.join(lines) + '\n')
        elif command[0] == 'antechamber':                 # -c mul: model charges, symmetry broken on purpose
            assert '-j' in command and command[command.index('-j') + 1] == '0'
            assert 'maxcyc=0' in command[command.index('-ek') + 1]
            src = (work / 'fragment_bonds.ac').read_text().splitlines()
            out, k = [], 0
            for l in src:
                if l.startswith('ATOM'):
                    e = l.split()[-1]
                    q = (0.15 if e == 'H' else -0.1 * len([1 for a, b in frag['bonds'] if k in (a, b) and frag['el'][a + b - k] == 'H']))
                    q += 0.01 * (-1) ** k                  # equivalent atoms differ by +-0.01
                    l = _ac_line(k + 1, l.split()[2][:4], [float(x) for x in l.split()[4:7]], q, e)
                    k += 1
                out.append(l)
            (work / 'fragment_mul.ac').write_text('\n'.join(out) + '\n')
        elif command[0] == 'am1bcc':
            (work / 'fragment_bcc.ac').write_text((work / 'fragment_pre.ac').read_text())
        elif command[0] == 'atomtype':
            lines = [l[:-10] + ('ha' if l.split()[-1] == 'H' else 'ca').rjust(10) if l.startswith('ATOM') else l
                     for l in (work / 'fragment_bcc.ac').read_text().splitlines()]
            (work / 'fragment_typed.ac').write_text('\n'.join(lines) + '\n')
    with patch.object(fp, '_run', side_effect=run):
        source = fp.am1bcc_charges(tmp_path, frag)
    assert source.startswith('antechamber' if antechamber_valid else 'connectivity')
    assert [x[0] for x in seen] == ['antechamber', 'antechamber', 'am1bcc', 'atomtype']
    assert seen[2][seen[2].index('-j') + 1] == '1'
    pre = [int(l.split()[4]) for l in (tmp_path / 'fragment_pre.ac').read_text().splitlines() if l.startswith('BOND')]
    ours = F.bond_codes(frag['el'], frag['bonds'])
    assert pre == ([{7: 8, 8: 7}.get(x, x) for x in ours] if antechamber_valid else ours) and 7 in pre and 8 in pre
    atoms = F.read_mol2_atoms(tmp_path / 'fragment_bcc.mol2')
    cls = F.symmetry_classes(frag['el'], [[(b, (0, 0, 0)) for b in
                                           [y if x == i else x for x, y in frag['bonds'] if i in (x, y)]]
                                          for i in range(len(frag['el']))])
    for k in set(cls):
        q = {round(atoms[i][2], 6) for i in range(len(cls)) if cls[i] == k}
        assert len(q) == 1                                 # equivalent atoms share one charge
    assert {a[1] for a in atoms} == {'ca', 'ha'}


def test_paired_types_are_set_per_atom_across_a_double_bond_of_one_class():
    # tetraphenylethylene: the two core carbons are one symmetry class, typed ce by class
    el, bonds = ['C', 'C'], [(0, 1)]
    for root in (0, 0, 1, 1):
        s0 = len(el)
        el += ['C'] * 6
        bonds += [(root, s0)] + [(s0 + k, s0 + (k + 1) % 6) for k in range(6)]
        for k in range(1, 6):
            el.append('H')
            bonds.append((s0 + k, len(el) - 1))
    nb = [[] for _ in el]
    for a, b in bonds:
        nb[a].append((b, (0, 0, 0)))
        nb[b].append((a, (0, 0, 0)))
    types = ['ce', 'ce'] + ['ha' if e == 'H' else 'ca' for e in el[2:]]
    new, note = F.pair_types(el, nb, types)
    assert sorted(new[:2]) == ['ce', 'cf'] and 'changed' in note           # ce=cf, not ce-ce
    same, _ = F.pair_types(el, nb, ['ce', 'cf'] + types[2:])
    assert same[:2] == ['ce', 'cf']                                        # already consistent: unchanged


def _rings_and_h(rings, extra, n):
    bonds = sorted({tuple(sorted((r[k], r[(k + 1) % len(r)]))) for r in rings for k in range(len(r))}
                   | {tuple(sorted(b)) for b in extra})
    el, deg = ['C'] * n, [0] * n
    for a, b in bonds:
        deg[a] += 1
        deg[b] += 1
    for i in range(n):
        for _ in range(3 - deg[i]):
            el.append('H')
            bonds.append((i, len(el) - 1))
    return el, bonds


@pytest.mark.parametrize('name, rings, extra, n, aromatic', [
    ('naphthalene', [[0, 1, 2, 3, 4, 5], [4, 6, 7, 8, 9, 5]], [], 10, 2),
    ('triphenylene', [[0, 1, 2, 3, 4, 5], [0, 1, 6, 7, 8, 9], [2, 3, 10, 11, 12, 13], [4, 5, 14, 15, 16, 17]],
     [], 18, 4),
    ('anthracene', [[0, 1, 2, 3, 4, 5], [4, 6, 7, 8, 9, 5], [7, 10, 11, 12, 13, 8]], [], 14, 2),   # 3 impossible
    ('quinodimethane', [[0, 1, 2, 3, 4, 5]], [(0, 6), (3, 7)], 8, 0),
])
def test_bond_codes_make_as_many_rings_aromatic_as_a_kekule_structure_allows(name, rings, extra, n, aromatic):
    el, bonds = _rings_and_h(rings, extra, n)
    c = F.bond_codes(el, bonds)
    assert F.valence_errors(el, bonds, c) == []
    idx = {frozenset(b): k for k, b in enumerate(bonds)}
    got = sum(all(c[idx[frozenset((r[k], r[(k + 1) % 6]))]] in (7, 8) for k in range(6)) for r in rings)
    assert got == aromatic


def test_keto_enamine_cut_moves_past_exocyclic_double_bonds():
    # ATFG-COF (Tp + hydrazine), keto-enamine: the ring's exocyclic C=CH and C=O
    # are double bonds, so the cut goes to the C-N single bond and caps sit on N
    from pathlib import Path
    src = F.read_cell(Path(__file__).parent / 'fixtures' / 'frameworks' / 'atfg_ketoenamine.xyz')
    o, _ = F.to_orthorhombic(src)
    c = F.replicate(o, 1, 1, 3)
    nb = F.bond_graph(c)
    unit, shift, cut, ring_units = F.units(c, nb)
    assert {''.join(sorted(c.el[i] + c.el[j])) for i, j, _ in cut} == {'CN'}
    frag = F.cut_fragment(c, nb, F.symmetry_classes(c.el, nb))
    bonds = [tuple(b) for b in frag['bonds']]
    capped = [[j for b in bonds if i in b for j in b if j != i][0]
              for i, o_ in enumerate(frag['origin']) if o_ is None]
    assert {frag['el'][j] for j in capped} == {'N'}
    assert F.valence_errors(frag['el'], bonds, F.bond_codes(frag['el'], bonds)) == []


def test_bond_codes_alkyne_is_a_triple_bond_and_allene_stays_cumulated():
    # diphenylacetylene: Ph-C#C-Ph, not Ph=C=C=Ph
    el = ['C'] * 14 + ['H'] * 10
    ring = lambda o: [(o + k, o + (k + 1) % 6) for k in range(6)]
    bonds = ring(0) + ring(6) + [(0, 12), (12, 13), (13, 6)]
    hs = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    bonds += [(c, 14 + k) for k, c in enumerate(hs)]
    c = F.bond_codes(el, bonds)
    assert c[13] == 3 and c[12] == 1 and c[14] == 1
    assert sorted(c[:6]) == [7, 7, 7, 8, 8, 8] and sorted(c[6:12]) == [7, 7, 7, 8, 8, 8]
    assert F.bond_codes(['O', 'C', 'O'], [(0, 1), (1, 2)]) == [2, 2]                 # CO2
    assert F.bond_codes(['C', 'C', 'C', 'H', 'H', 'H', 'H'],
                        [(0, 1), (1, 2), (0, 3), (0, 4), (2, 5), (2, 6)])[:2] == [2, 2]   # allene


def test_bond_codes_with_odd_rings():
    # pyrrole C4H4NH and thiophene C4H4S: five-membered rings (the graph is not bipartite)
    for het, extra in (('N', 1), ('S', 0)):
        el = ['C'] * 4 + [het] + ['H'] * (4 + extra)
        bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)] + [(k, 5 + k) for k in range(4)]
        if extra:
            bonds.append((4, 9))                                 # N-H
        c = F.bond_codes(el, bonds)
        assert F.valence_errors(el, bonds, c) == []
        assert sorted(c[:5]) == [1, 1, 1, 2, 2]                 # C=C-C=C, single bonds to the heteroatom
    with pytest.raises(ValueError):          # allyl radical CH2=CH-CH2*: three atoms need a double bond,
        F.bond_codes(['C'] * 3 + ['H'] * 5,  # an odd group, so an error, never a silent wrong structure
                     [(0, 1), (1, 2), (0, 3), (0, 4), (1, 5), (2, 6), (2, 7)])


def test_porphyrin_cof_gets_a_valid_kekule_structure():
    # DhaTph-COF (porphyrin + dihydroxyterephthalaldehyde): the macrocycle's pyrroles are
    # odd rings, where a bipartite augmenting-path matching left four carbons one bond short
    from pathlib import Path
    cell = F.read_cell(Path(__file__).parent / 'fixtures' / 'frameworks' / 'dhatph_monolayer.xyz')
    o, _ = F.to_orthorhombic(cell)
    per, _ = F.periodicity(o, None)
    big, _ = F.centre_on_node(o, per)
    nb = F.bond_graph(big)
    pairs = F.periodic_bonds(nb)
    codes = F.bond_codes(big.el, pairs)
    assert F.valence_errors(big.el, pairs, codes) == []
    assert sum(c in (7, 8) for c in codes) == 72                 # all 12 six-membered rings aromatic


def _dhatph():
    from pathlib import Path
    cell = F.read_cell(Path(__file__).parent / 'fixtures' / 'frameworks' / 'dhatph_monolayer.xyz')
    o, _ = F.to_orthorhombic(cell)
    per, _ = F.periodicity(o, None)
    big, _ = F.centre_on_node(o, per)
    nb = F.bond_graph(big)
    classes = F.symmetry_classes(big.el, nb)
    return big, nb, classes, F.cut_fragment(big, nb, classes)


def test_copy_types_reports_an_impossible_typing():
    """A three-membered ring of one class, where the fragment only shows alternating
    cc-cd bonds: an odd ring cannot alternate, so the solver must report it (the
    caller then falls back to per-class types), never return a wrong typing."""
    nb = [[(1, (0, 0, 0)), (2, (0, 0, 0))], [(0, (0, 0, 0)), (2, (0, 0, 0))], [(0, (0, 0, 0)), (1, (0, 0, 0))]]
    frag = {'origin': [0, 1, 2, 0], 'capdist': [9, 9, 9, 9], 'bonds': [(0, 1), (1, 2), (2, 3)]}
    types, unsolved = F.copy_types(nb, [0, 0, 0], frag, ['cc', 'cd', 'cc', 'cd'])
    assert sorted(unsolved) == [0, 1, 2] and types == [None, None, None]


def test_copy_types_reproduces_antechambers_porphyrin_typing():
    """DhaTph-COF with antechamber's own typing of the fragment (AmberTools 24, from a real
    run; the fixture's atoms are the fragment cut_fragment gives for this cell). Antechamber
    splits six porphyrin classes between paired types, e.g. the meso carbons 2 ce + 2 cf.
    Types chosen only so that each bond's type pair occurs in the fragment made all eight
    meso carbons ce, and LEaP found no parameters for nc-cd-ce angles or na-cc-ce-cc
    torsions. Matching whole bond environments reproduces antechamber's split and leaves
    no bonded term of the cell outside the fragment's."""
    from pathlib import Path
    big, nb, classes, frag = _dhatph()
    mol2 = Path(__file__).parent / 'fixtures' / 'frameworks' / 'dhatph_fragment_bcc.mol2'
    ftypes = [t for _, t, _ in F.read_mol2_atoms(mol2)]
    assert len(ftypes) == len(frag['el']) and all(
        t[0] == e[0].lower() for t, e in zip(ftypes, frag['el']))
    types, unsolved = F.copy_types(nb, classes, frag, ftypes)
    assert unsolved == []
    cell_bonds = [tuple(b) for b in F.periodic_bonds(nb)]
    assert F.term_coverage(cell_bonds, types, [tuple(b) for b in frag['bonds']], ftypes) == []
    assert F.type_pair_check(classes, types, cell_bonds, frag, mol2) == []
    meso = classes[frag['origin'][ftypes.index('cf')]]
    assert sorted(Counter(t for t, c in zip(types, classes) if c == meso).items()) == [('ce', 4), ('cf', 4)]


def test_term_coverage_names_what_the_fragment_lacks():
    """Propane typed c3-c3-c3 in the fragment; a cell typed c3-c2-c3 has a bond, an angle
    and no torsion that the fragment lacks."""
    bonds = [(0, 1), (1, 2)]
    assert F.term_coverage(bonds, ['c3', 'c3', 'c3'], bonds, ['c3', 'c3', 'c3']) == []
    assert F.term_coverage(bonds, ['c3', 'c2', 'c3'], bonds, ['c3', 'c3', 'c3']) == [
        'bond c2-c3 is in the cell but not in the fragment',
        'angle c3-c2-c3 is in the cell but not in the fragment']


def test_the_shipped_sets_hold_the_pbe0_fits():
    """dynemol_agent/data/cof: imine (C=N of an N-aryl imine, N-aryl, C-aryl), azine (C=N) and
    porphyrin (meso-aryl) terms fitted to PBE0, one entry per GAFF2 type pattern; the two-term
    N-aryl torsion is read as one torsion."""
    sets = {s['name']: s['torsions'] for s in F.cof_parameter_sets()}
    assert sorted(sets) == ['azine_pbe0', 'imine_pbe0', 'porphyrin_pbe0']
    cn, caryl = ((2, 17.0, 180.0, 2.0),), ((1, 1.0, 180.0, 2.0),)
    naryl = ((1, 0.8, 180.0, 2.0), (1, 0.25, 0.0, 4.0))
    assert sets['imine_pbe0'] == {
        ('X', 'cf', 'ne', 'ca'): cn, ('X', 'ce', 'nf', 'ca'): cn,
        ('X', 'ca', 'ne', 'cf'): naryl, ('X', 'ca', 'nf', 'ce'): naryl,
        ('X', 'ca', 'cf', 'ne'): caryl, ('X', 'ca', 'ce', 'nf'): caryl,
        ('X', 'ca', 'cf', 'h4'): caryl, ('X', 'ca', 'ce', 'h4'): caryl}
    assert sets['azine_pbe0'] == {('X', 'cf', 'ne', 'ne'): ((2, 22.0, 180.0, 2.0),),
                                  ('X', 'ce', 'nf', 'nf'): ((2, 22.0, 180.0, 2.0),)}
    meso, ring = ((1, 1.1, 180.0, 2.0),), ((1, 2.0, 180.0, 2.0),)
    assert sets['porphyrin_pbe0'] == {**{('X', 'ca', a, b): meso for a in ('ce', 'cf') for b in ('cc', 'cd')},
                                      **{('X', b, a, 'X'): ring for a in ('ce', 'cf') for b in ('cc', 'cd')}}


def test_cof_parameters_select_the_linkage_torsions():
    """Imine C=N (N-aryl side), azine C=N (N-N side), N-aryl and C-aryl bonds are matched in either
    direction, each by its own entry; single bonds (ce-ne, N-N, a C-N bond whose N is not doubly
    bonded) and aromatic rings keep parmchk2/GAFF2's terms."""
    torsions = {('ca', 'cf', 'ne', 'ca'), ('ca', 'ne', 'cf', 'h4'), ('ca', 'ca', 'ne', 'cf'),
                ('ca', 'ca', 'nf', 'ce'), ('ca', 'ca', 'cf', 'ne'), ('cf', 'ne', 'ne', 'cf'),
                ('ca', 'ca', 'ne', 'ce'), ('ca', 'ce', 'ne', 'ca'), ('ca', 'ca', 'ca', 'ca'), ('h4', 'ce', 'nf', 'nf'),
                ('ca', 'ca', 'cf', 'h4')}
    got = F.match_cof_parameters(torsions, F.cof_parameter_sets())
    assert {t: src for t, (_, src) in got.items()} == {
        ('ca', 'cf', 'ne', 'ca'): 'imine_pbe0 X-cf-ne-ca', ('ca', 'ne', 'cf', 'h4'): 'imine_pbe0 X-cf-ne-ca',
        ('h4', 'ce', 'nf', 'nf'): 'azine_pbe0 X-ce-nf-nf',
        ('ca', 'ca', 'ne', 'cf'): 'imine_pbe0 X-ca-ne-cf', ('ca', 'ca', 'nf', 'ce'): 'imine_pbe0 X-ca-nf-ce',
        ('ca', 'ca', 'cf', 'ne'): 'imine_pbe0 X-ca-cf-ne', ('ca', 'ca', 'cf', 'h4'): 'imine_pbe0 X-ca-cf-h4'}


def test_cof_parameters_on_the_dhatph_fragment():
    """The real GAFF2 types of the DhaTph fragment (AmberTools 24): the imine linkage, the four
    meso-phenyl torsions and every torsion about the meso-alpha bonds of the porphyrin ring (in all
    four type pairings, antechamber's break of the paired types included) are matched, without
    overlaps; nothing else is."""
    text = (Path(__file__).parent / 'fixtures' / 'frameworks' / 'dhatph_fragment_bcc.mol2').read_text()
    atoms = text.split('@<TRIPOS>ATOM')[1].split('@<TRIPOS>BOND')[0].strip().splitlines()
    bl = text.split('@<TRIPOS>BOND')[1].split('@<TRIPOS>')[0].strip().splitlines()
    types = [a.split()[5] for a in atoms]
    bonds = [(int(b.split()[1]) - 1, int(b.split()[2]) - 1) for b in bl]
    got = F.match_cof_parameters(F.bonded_terms(len(types), bonds, types)['torsion'], F.cof_parameter_sets())
    by = {}
    for t, (_, src) in got.items():
        by.setdefault(src.split()[1], set()).add('-'.join(t))
    assert {k: len(v) for k, v in by.items()} == {
        'X-ca-ce-cc': 1, 'X-ca-ce-cd': 1, 'X-ca-cf-cc': 1, 'X-ca-cf-cd': 1,           # meso-phenyl
        'X-ca-ce-h4': 1, 'X-ca-ce-nf': 1, 'X-ca-nf-ce': 1, 'X-ce-nf-ca': 2,           # imine
        'X-cc-ce-X': 8, 'X-cc-cf-X': 10, 'X-cd-ce-X': 6, 'X-cd-cf-X': 4}             # ring, meso-alpha (28)
    assert by['X-ce-nf-ca'] == {'ca-ce-nf-ca', 'ca-nf-ce-h4'} and 'ca-cf-cc-na' in by['X-cc-cf-X']


def test_cof_parameter_sets_are_checked(tmp_path):
    """A set holds DIHE entries only, a multi-term torsion ends with a positive periodicity, and two
    entries (of one set or of two) may not match the same torsion."""
    head = 'remark\nDIHE\n'
    (tmp_path / 'a.frcmod').write_text(head + 'X -cf-ne-X    2   10.000       180.000           2.000\n')
    (tmp_path / 'b.frcmod').write_text(head + 'ca-cf-ne-X    2    9.000       180.000           2.000\n')
    sets = F.cof_parameter_sets(tmp_path)
    assert F.match_cof_parameters({('h4', 'cf', 'ne', 'ca')}, sets) == {
        ('h4', 'cf', 'ne', 'ca'): (((2, 10.0, 180.0, 2.0),), 'a X-cf-ne-X')}
    with pytest.raises(ValueError, match='more than one'):
        F.match_cof_parameters({('ca', 'cf', 'ne', 'ca')}, sets)
    bad = tmp_path / 'bad'
    bad.mkdir()
    (bad / 'c.frcmod').write_text('remark\nBOND\nca-ne  300.0  1.40\n')
    with pytest.raises(ValueError, match='only DIHE'):
        F.cof_parameter_sets(bad)
    (bad / 'c.frcmod').write_text(head + 'X -cf-ne-X    1    1.000       180.000          -2.000\n')
    with pytest.raises(ValueError, match='negative periodicity'):
        F.cof_parameter_sets(bad)


PARMCHK2_TAPB = """Remark line goes here
MASS

BOND

ANGLE

DIHE
h4-cf-ne-ca   2    1.600       180.000           2.000      same as X -cf-nf-X , penalty score=138.0
ca-cf-ne-ca   1    0.400         0.000           3.000      same as c2-ce-ne-c2, penalty score=492.0
ca-ca-cf-ne   4    4.000       180.000          -2.000      same as ca-ce-ce-n2
ca-ca-cf-ne   1    0.820       180.000           1.000      same as ca-ce-ce-n2, penalty score=936.0

IMPROPER
ca-h4-cf-ne         1.1          180.0         2.0          Using the default value

NONBON

"""


def test_replace_torsions_rewrites_a_parmchk2_frcmod():
    """TAPB-PDA's DIHE section (AmberTools 24): the two C=N torsions and parmchk2's three-term C-aryl
    estimate are replaced, the N-aryl torsion (from a gaff2.dat wildcard, so absent) is added with
    its two Fourier terms, everything else is kept."""
    terms = F.match_cof_parameters({('ca', 'cf', 'ne', 'ca'), ('ca', 'ne', 'cf', 'h4'), ('ca', 'ca', 'ne', 'cf'),
                                    ('ca', 'ca', 'cf', 'ne')}, F.cof_parameter_sets())
    new = F.replace_torsions(PARMCHK2_TAPB, terms)
    dihe = new.split('DIHE\n')[1].split('\n\nIMPROPER')[0].splitlines()
    assert dihe == [
        'ca-ca-cf-ne   1    1.000       180.000           2.000      imine_pbe0 X-ca-cf-ne (dynemol-agent COF parameters)',
        'ca-ca-ne-cf   1    0.800       180.000          -2.000      imine_pbe0 X-ca-ne-cf (dynemol-agent COF parameters)',
        'ca-ca-ne-cf   1    0.250         0.000           4.000      imine_pbe0 X-ca-ne-cf (dynemol-agent COF parameters)',
        'ca-cf-ne-ca   2   17.000       180.000           2.000      imine_pbe0 X-cf-ne-ca (dynemol-agent COF parameters)',
        'ca-ne-cf-h4   2   17.000       180.000           2.000      imine_pbe0 X-cf-ne-ca (dynemol-agent COF parameters)']
    assert 'ca-h4-cf-ne         1.1' in new and new.endswith('NONBON\n\n')
    assert F.replace_torsions(new, terms) == new                           # idempotent
    assert F.frcmod_penalties(new) == []                                   # replaced terms are not estimates
    bare = 'remark\nMASS\n\nBOND\n\nANGLE\n\nIMPROPER\n\nNONBON\n'
    added = F.replace_torsions(bare, {('ca', 'cf', 'ne', 'ca'): terms[('ca', 'cf', 'ne', 'ca')]})
    assert 'DIHE\nca-cf-ne-ca   2   17.000' in added and added.index('DIHE') < added.index('IMPROPER')


def test_layer_wave_finds_the_wave_of_a_bent_sheet():
    """A sheet of heavy atoms bent by one cosine along y: the wave is found with its amplitude,
    wavelength and phase-free share; random ring-like scatter fits no single wave; hydrogens are
    left out; only layers (two periodic axes) are measured."""
    rng = np.random.default_rng(3)
    L = np.array([24., 42., 30.])
    g = np.array([(x, y) for x in np.arange(0, L[0], 1.2) for y in np.arange(0, L[1], 1.4)])
    z = 1.5 * np.cos(2 * np.pi * g[:, 1] / L[1] + 0.7)
    el = ['C'] * len(g) + ['H'] * 20
    xyz = np.c_[np.r_[g[:, 0], rng.uniform(0, 24, 20)], np.r_[g[:, 1], rng.uniform(0, 42, 20)],
                np.r_[z, rng.uniform(-9, 9, 20)]]
    w = F.layer_wave(F.Cell(el, xyz, np.diag(L)), (1, 1, 0))
    assert w['wave_vector'] == [0, 1] and w['axes'] == 'xy'
    assert abs(w['amplitude_A'] - 1.5) < 0.01 and abs(w['wavelength_A'] - 42) < 1e-9 and w['share'] > 0.99
    noisy = F.Cell(['C'] * len(g), np.c_[g, rng.normal(0, 0.4, len(g))], np.diag(L))
    w = F.layer_wave(noisy, (1, 1, 0))
    assert w['amplitude_A'] < F.LAYER_WAVE_NOTE_A / 2 and w['share'] < 0.1
    assert F.layer_wave(noisy, (1, 1, 1)) is None and F.layer_wave(noisy, (1, 0, 0)) is None


def test_expand_cell_scales_a_and_b_with_the_atoms():
    """Hexagonal cell: a and b 1% longer, c unchanged, fractional coordinates kept."""
    M = np.array([[20., 0, 0], [-10., 10 * np.sqrt(3), 0], [0, 0, 30.]])
    c = F.Cell(['C', 'N'], np.array([[1., 2., 3.], [-4., 8., -2.]]), M)
    e = F.expand_cell(c, 1)
    assert np.allclose(e.M[:2], 1.01 * M[:2]) and np.allclose(e.M[2], M[2])
    assert np.allclose(e.frac(), c.frac()) and np.allclose(e.xyz[:, 2], c.xyz[:, 2])


def test_paired_type_breaks():
    """An atom whose paired types give it two double bonds is reported: a consistent chain
    (ce=cf-cf=ce) has none; cd-cc-cd breaks at the cc. Round the porphyrin ring of the real DhaTph
    fragment (AmberTools 24) antechamber breaks the pattern at one meso carbon and one alpha carbon."""
    assert F.paired_type_breaks(['ce', 'cf', 'cf', 'ce'], [(0, 1), (1, 2), (2, 3)]) == []
    assert F.paired_type_breaks(['cd', 'cc', 'cd', 'ca'], [(0, 1), (1, 2), (2, 3)]) == [(1, 'cc', [(0, 'cd'), (2, 'cd')])]
    text = (Path(__file__).parent / 'fixtures' / 'frameworks' / 'dhatph_fragment_bcc.mol2').read_text()
    atoms = text.split('@<TRIPOS>ATOM')[1].split('@<TRIPOS>BOND')[0].strip().splitlines()
    bl = text.split('@<TRIPOS>BOND')[1].split('@<TRIPOS>')[0].strip().splitlines()
    types = [a.split()[5] for a in atoms]
    bonds = [(int(b.split()[1]) - 1, int(b.split()[2]) - 1) for b in bl]
    got = F.paired_type_breaks(types, bonds)
    assert [(i + 1, t) for i, t, _ in got] == [(46, 'cc'), (52, 'cf')]
