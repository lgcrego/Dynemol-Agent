"""Periodic framework geometry, fragment cut and charge transfer (numpy only)."""
from collections import Counter
import math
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
    for prog in ('antechamber', 'parmchk2', 'tleap'):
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
        prepare_framework(xyz, out, supercell=(1,), cutoff=10.)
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
