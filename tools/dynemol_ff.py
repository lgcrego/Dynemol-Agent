"""Export a single-residue, standard GAFF2 Amber topology for Dynemol."""
from pathlib import Path
from math import isclose, isfinite
import parmed as pmd


def _gaff_improper_order(values):
    """Inverse of the reader's GAFF_order=[3,2,1,4] (self-inverse)."""
    return (values[2], values[1], values[0], values[3])


def _improper_type_key(types):
    """Canonicalize in INTERNAL order, using the reader's flag1/flag2.

    The reader matches (a,b,c,d) and (a,c,b,d), not full reversal.
    This equivalence is for parameter lookup only, not geometry.
    """
    a, b, c, d = types
    return (a, min(b, c), max(b, c), d)


def export_dynemol(prmtop, inpcrd, workdir):
    s = pmd.load_file(str(prmtop), xyz=str(inpcrd))
    if len(s.residues) != 1 or not s.atoms:
        raise ValueError('Expected one nonempty molecular residue')
    residue = s.residues[0].name.upper()
    if len(residue) != 3 or not residue.isalnum() or residue == 'HOH':
        raise ValueError('Expected a three-character non-DWFF residue name')
    if s.impropers:
        raise NotImplementedError('Harmonic improper objects are not supported; '
                                  'expected periodic Amber dihedral impropers')
    if s.urey_bradleys or s.cmaps or s.adjusts:
        raise NotImplementedError('Additional interaction terms not supported')

    def label(a):
        return a.type.upper()

    types = {}
    for a in s.atoms:
        t = label(a)
        if not t.isalnum() or len(t) > 4 or t == 'X':
            raise ValueError(f'Unsupported atom type: {t}')
        values = (a.type, a.mass, a.epsilon, a.rmin)
        if t in types and types[t] != values:
            raise ValueError(f'Conflicting parameters for {t}')
        types[t] = values

    origins = {}

    def register(table, atoms, values, *, improper=False):
        key = tuple(label(a) for a in atoms)
        if improper:
            key = _improper_type_key(key)
            kind = 'improper dihedral'
        else:
            key = min(key, key[::-1])
            kind = {2: 'bond', 3: 'angle', 4: 'proper dihedral'}[len(atoms)]
        origin_key = (kind, key)
        identity = tuple(f'{a.idx+1}:{a.name}({label(a)})' for a in atoms)
        if key in table and table[key] != values:
            convention = (' Parameters are (K [kcal/mol], periodicity, phase [degrees]).'
                          if len(atoms) == 4 else '')
            raise ValueError(
                f'Conflicting bonded parameters for {key} ({kind}).\n'
                f'  Source: Amber topology {prmtop}\n'
                f'  First interaction: {" - ".join(origins[origin_key])}: {table[key]}\n'
                f'  Conflicting interaction: {" - ".join(identity)}: {values}\n'
                f'  The Amber topology assigns different parameter lists to the same '
                f'canonical atom-type sequence.{convention}\n'
                '  Dynemol export cannot represent this assignment using its current '
                'type-based parameter mapping. No parameters have been changed.\n'
                '  Inspect the Amber topology, atom typing and LEaP parameter matching. '
                'The underlying cause is not established by this check. If independently '
                'validated parameters are available, supply an explicit --frcmod override '
                'and repeat preparation in a fresh directory.')
        if key not in table:
            origins[origin_key] = identity
        table[key] = values

    bonds, angles, torsions, impropers = {}, {}, {}, {}
    for b in s.bonds:
        register(bonds, (b.atom1, b.atom2), (b.type.k, b.type.req))
    for a in s.angles:
        register(angles, (a.atom1, a.atom2, a.atom3),
                 (a.type.k, a.type.theteq, 0.0, 0.0))

    # Group Fourier terms by physical torsion, avoiding duplicate PSF entries.
    paths, improper_paths = {}, {}
    for d in s.dihedrals:
        atoms = (d.atom1, d.atom2, d.atom3, d.atom4)
        ids = tuple(a.idx + 1 for a in atoms)
        # Preserve the exact Amber atom sequence for impropers. In particular,
        # the reader's parameter matching permutations are not geometric ones.
        if d.improper:
            if len(set(ids)) != 4:
                raise ValueError('Improper torsion must contain four distinct atoms')
            key, table = ids, improper_paths
        else:
            key, table = min(ids, ids[::-1]), paths
        if key not in table:
            table[key] = (atoms, [])
        terms = d.type if isinstance(d.type, pmd.topologyobjects.DihedralTypeList) else [d.type]
        for term in terms:
            if d.improper:
                # Improper records do not generate scaled 1-4 interactions.
                # Restrict this first implementation to conventional GAFF
                # phases (LEaP can store 180 deg slightly off the exact value).
                if (not all(isfinite(v) for v in (term.phi_k, term.per, term.phase))
                        or term.phi_k < 0 or term.per < 1
                        or term.per != int(term.per)
                        or abs(term.phase - 180.0 * round(term.phase / 180.0)) > 1e-3):
                    raise NotImplementedError(
                        'Unsupported GAFF periodic improper parameters: '
                        f'{term.phi_k}, {term.per}, {term.phase}')
            elif not (isclose(term.scee, 1.2) and isclose(term.scnb, 2.0)):
                raise ValueError('Nonstandard GAFF2 1-4 scaling')
            table[key][1].append((term.phi_k, term.per, term.phase))
    for atoms, terms in paths.values():
        if len(terms) > 5:
            raise ValueError('Dynemol supports at most five Fourier terms')
        register(torsions, atoms, tuple(sorted(terms)))
    for atoms, terms in improper_paths.values():
        if not terms or len(terms) > 5:
            raise ValueError('Dynemol supports one to five improper Fourier terms')
        register(impropers, atoms, tuple(sorted(terms)), improper=True)

    # The current reader uses fixed numbers of connectivity groups per line.
    psf = [f'REMARKS {residue} generated from Amber', '', f'{len(s.atoms):8d} !NATOM']
    for a in s.atoms:
        psf.append(f'{a.idx+1:8d} SYS 1 {residue} {label(a)} {label(a)} '
                   f'{a.charge:.10f} {a.mass:.8f}')

    def section(name, groups, width):
        psf.extend(['', f'{len(groups):8d} !{name}'])
        for i in range(0, len(groups), width):
            psf.append(' '.join(f'{j:6d}' for g in groups[i:i+width] for j in g))


    section('NBOND', [(b.atom1.idx+1, b.atom2.idx+1) for b in s.bonds], 4)
    section('NTHETA', [(a.atom1.idx+1, a.atom2.idx+1, a.atom3.idx+1) for a in s.angles], 3)
    section('NPHI', list(paths), 2)
    section('NIMPHI', [_gaff_improper_order(ids) for ids in improper_paths], 2)
    psf.extend(['', '       0 !AD-HOC: flex'])

    prm = ['! Generated from Amber topology', 'FF-sets',
           '! comb-rule SCNB SCEE', '2 2.0 1.2', 'ATOMS']
    for i, (t, (_, mass, eps, radius)) in enumerate(types.items(), 1):
        prm.append(f'MASS {i} {t} {mass:.8f}')
    for heading, table in [('BONDS', bonds), ('ANGLES', angles), ('DIHEDRALS', torsions)]:
        prm.append(heading)
        for key, values in table.items():
            for term in (values if heading == 'DIHEDRALS' else [values]):
                prm.append(' '.join(key) + ' ' + ' '.join(f'{v:.10g}' for v in term))
    prm.append('IMPROPERS')
    for key, terms in impropers.items():
        for term in terms:
            prm.append(' '.join(_gaff_improper_order(key)) + ' '
                       + ' '.join(f'{v:.10g}' for v in term))
    prm.append('NONBONDED')
    for t, (_, mass, eps, radius) in types.items():
        prm.append(f'{t} LJ {eps:.10g} {radius:.10g} {eps:.10g} {radius:.10g}')
    prm.extend(['SPECIALPAIRS', 'END'])

    # Single-molecule template for Packmol, not a complete periodic input.pdb.
    pdb = []
    for a, xyz in zip(s.atoms, s.coordinates):
        element = pmd.periodic_table.Element[a.atomic_number]
        if not a.atomic_number:
            raise ValueError('Unknown atomic element')
        x, y, z = xyz
        pdb.append(f'ATOM  {a.idx+1:5d} {label(a):<4s} {residue:3s}  {1:4d}    '
                   f'{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {element:>2s}')
    pdb.append('END')
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    outputs = {f'{residue}.psf': psf, 'input.prm': prm, f'{residue}.pdb': pdb}
    if any((workdir / name).exists() for name in outputs):
        raise FileExistsError('Use a fresh output directory')
    for name, lines in outputs.items():
        (workdir / name).write_text('\n'.join(lines) + '\n')
    return tuple(workdir / name for name in outputs)

