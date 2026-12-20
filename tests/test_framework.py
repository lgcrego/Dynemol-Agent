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
    o, notes = F.to_layer_orthorhombic(c, spacer=None)
    assert o.n == 4 and o.is_orthorhombic()
    assert np.allclose(np.diag(o.M)[:2], [2.46, 2.46 * math.sqrt(3)])
    with pytest.raises(AgentError, match='too small'):
        F.bond_graph(o)
    big = F.replicate(o, 2, 2)
    nb = F.bond_graph(big)
    assert all(len(x) == 3 for x in nb)
    assert set(F.symmetry_classes(big.el, nb)) == {0}
    assert any('orthorhombic' in n for n in notes)


def test_spacer_centres_layer_and_rejects_thin_vacuum():
    o, notes = F.to_layer_orthorhombic(graphene(), spacer=40.)
    assert o.M[2, 2] == 40. and np.allclose(o.xyz[:, 2], 20.)
    with pytest.raises(AgentError):
        F.to_layer_orthorhombic(graphene(), spacer=5.)


def test_oblique_cell_is_refused():
    M = F.cell_from_parameters(3., 4., 20., 90, 90, 105)
    with pytest.raises(AgentError):
        F.to_layer_orthorhombic(F.Cell(['C'], [[0, 0, 10]], M))


def test_replication_for_cutoff():
    c = polyphenylene()
    assert F.replication_for_cutoff(c, 10., (1, 1, 0)) == (5, 2, 1)
    big = F.replicate(c, 2, 1)
    assert big.n == 2 * c.n and np.isclose(big.M[0, 0], 2 * c.M[0, 0])


def test_fused_framework_has_no_cuttable_bond():
    o, _ = F.to_layer_orthorhombic(graphene())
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
    inp = tmp_path / 'cell.inp'
    inp.write_text('&FORCE_EVAL\n &SUBSYS\n  &CELL\n   A 2.46 0 0\n   B -1.23 2.130422 0\n'
                   '   C 0 0 20\n   PERIODIC XYZ\n  &END CELL\n')
    xyz = tmp_path / 'g.xyz'
    xyz.write_text('2\n\nC 0 1.42028 10\nC 1.23 0.71014 10\n')
    g = F.read_cell(xyz, str(inp))
    assert g.n == 2 and np.isclose(g.lengths_angles()[1][2], 120, atol=1e-3)
    with pytest.raises(AgentError, match='no cell'):
        F.read_cell(xyz)


def test_framework_inputs_pass_card_validation(tmp_path):
    from dynemol_agent.framework_prepare import write_dynemol_pdb, write_framework_card
    from dynemol_agent.card_validation import validate_card
    c = F.replicate(polyphenylene(), 6, 3)
    write_dynemol_pdb(tmp_path / 'input.pdb', c, ['CA' if e == 'C' else 'HA' for e in c.el], 'COF')
    write_framework_card(tmp_path / 'card.inpt', 'COF', c.n, 300., 12., 0.25, (1, 1, 0))
    result = validate_card(tmp_path / 'card.inpt', tmp_path / 'input.pdb', system_kind='periodic')
    assert result.ok, result.errors
    assert 'pressure_relaxation_time' not in (tmp_path / 'card.inpt').read_text()
