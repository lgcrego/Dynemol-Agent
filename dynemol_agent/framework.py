"""Periodic covalent frameworks (COF layers, stacks, 3D nets): cell, fragment and charges.

Antechamber cannot type or charge an infinite structure, so the route is:

  1. read the structure and its cell from one file (PDB with CRYST1, CIF, or
     XYZ with T_a/T_b/T_c), find the smallest orthorhombic supercell (Dynemol
     takes orthorhombic boxes only), read the periodicity of each axis from
     the structure, and replicate for the cutoff;
  2. cut a finite, H-capped fragment from the periodic bond graph by whole
     units (ring systems and the chains between them), large enough that
     every symmetry class of the framework has an atom more than CAP_SHELL
     bonds from any cap;
  3. antechamber (AM1-BCC, GAFF2) types and charges the fragment;
  4. types and charges go back to the cell by symmetry class
     (Weisfeiler-Lehman on the periodic graph), atoms near the caps excluded,
     and the cell is neutralized. The periodic mol2 carries every bond,
     including those across the boundary, for tleap.

Needs only numpy. Coordinates are Cartesian in angstrom; the cell is a 3x3
matrix whose rows are the vectors a, b, c.
"""
from collections import Counter, defaultdict, deque
from itertools import product
from math import radians, cos, sin, sqrt, degrees, acos, atan2
import sys
import re
from pathlib import Path
import numpy as np

try:
    from .errors import AgentError
except ImportError:
    from dynemol_agent.errors import AgentError

RCOV = {'H': 0.31, 'B': 0.84, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57,
        'Si': 1.11, 'P': 1.07, 'S': 1.05, 'Cl': 1.02, 'Br': 1.20}
Z = {'H': 1, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Si': 14, 'P': 15, 'S': 16,
     'Cl': 17, 'Br': 35}
XH = {'B': 1.19, 'C': 1.09, 'N': 1.01, 'O': 0.97, 'Si': 1.48, 'S': 1.34, 'P': 1.42}
CAP_SHELL = 3          # atoms within this many bonds of a cap give no charge (first level)
MAX_FRAGMENTS = 4      # antechamber runs at most while converging the charges
CHARGE_RESIDUAL_LIMIT = 1e-3   # e per atom: class charges count as converged below this
SMALL_RING = 8         # largest ring treated as a ring (pores are larger)
MAX_FRAGMENT = 400     # atoms; AM1-BCC on more than this is slow


class Cell:
    """Elements, Cartesian coordinates and cell vectors (rows)."""

    def __init__(self, elements, xyz, vectors):
        self.el = [e[0].upper() + e[1:].lower() for e in elements]
        self.xyz = np.asarray(xyz, float)
        self.M = np.asarray(vectors, float)
        unknown = sorted(set(self.el) - set(RCOV))
        if unknown:
            raise AgentError(f'Unsupported element(s) {", ".join(unknown)} in the framework.',
                             stage='framework', fix='extend RCOV/XH in framework.py.')

    @property
    def n(self):
        return len(self.el)

    def frac(self, xyz=None):
        return (self.xyz if xyz is None else xyz) @ np.linalg.inv(self.M)

    def lengths_angles(self):
        a, b, c = self.M
        L = [float(np.linalg.norm(v)) for v in (a, b, c)]
        ang = lambda u, v: degrees(acos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))
        return L, [ang(b, c), ang(a, c), ang(a, b)]

    def is_orthorhombic(self, tol=1e-6):
        return np.all(np.abs(self.M - np.diag(np.diag(self.M))) < tol)


def cell_from_parameters(a, b, c, alpha=90., beta=90., gamma=90.):
    """Standard orientation: a along x, b in the xy plane."""
    al, be, ga = radians(alpha), radians(beta), radians(gamma)
    cx = c * cos(be)
    cy = c * (cos(al) - cos(be) * cos(ga)) / sin(ga)
    return np.array([[a, 0, 0], [b * cos(ga), b * sin(ga), 0],
                     [cx, cy, sqrt(max(c * c - cx * cx - cy * cy, 0.))]])


# ------------------------------------------------------------------ reading
def read_pdb(path):
    el, xyz, M = [], [], None
    for line in open(path):
        if line.startswith('CRYST1'):
            p = [float(line[i:j]) for i, j in ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))]
            M = cell_from_parameters(*p)
        elif line.startswith(('ATOM', 'HETATM')):
            e = line[76:78].strip()
            if not e:
                raise AgentError(f'{path}: atom without an element symbol (PDB columns 77-78).',
                                 stage='input', fix='write the element symbols into columns 77-78.')
            el.append(e)
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if M is None:
        raise AgentError(f'{path}: no CRYST1 record, so the periodic cell is unknown.',
                         stage='input', fix='add a CRYST1 record (a b c alpha beta gamma).')
    return Cell(el, xyz, M)


def _cif_number(s):
    return float(re.sub(r'\(.*\)', '', s))


def _fraction(text):
    num, _, den = text.partition('/')
    return float(num) / (float(den) if den else 1.)


def _symop(text):
    """'-x+y, z+1/2, ...' -> (R, t) acting on fractional coordinates."""
    R, t = np.zeros((3, 3)), np.zeros(3)
    for row, part in enumerate(text.replace("'", '').replace('"', '').lower().split(',')):
        for sign, coef, tok in re.findall(r'([+-]?)\s*(\d*\.?\d*(?:/\d+)?)\s*\*?\s*([xyz]?)', part.replace(' ', '')):
            if not coef and not tok:
                continue
            s = -1. if sign == '-' else 1.
            if tok:
                R[row, 'xyz'.index(tok)] += s * (_fraction(coef) if coef else 1.)
            else:
                t[row] += s * _fraction(coef)
    return R, t


def read_cif(path):
    """Minimal CIF reader: cell, fractional sites and symmetry operations."""
    words = []
    for line in open(path):
        line = line.split('#')[0] if not line.lstrip().startswith(';') else line
        words.append(line.rstrip('\n'))
    tags, loops, i = {}, [], 0
    while i < len(words):
        s = words[i].strip()
        if s.lower() == 'loop_':
            head, rows = [], []
            i += 1
            while i < len(words) and words[i].strip().startswith('_'):
                head.append(words[i].strip().lower()); i += 1
            while i < len(words) and words[i].strip() and not words[i].strip().startswith(('_', 'loop_', 'data_')):
                rows += re.findall(r"'[^']*'|\"[^\"]*\"|\S+", words[i]); i += 1
            loops.append((head, [rows[k:k + len(head)] for k in range(0, len(rows) - len(head) + 1, len(head))]))
            continue
        if s.startswith('_'):
            k, _, v = s.partition(' ')
            tags[k.lower()] = v.strip().strip("'\"")
        i += 1
    keys = ('length_a', 'length_b', 'length_c', 'angle_alpha', 'angle_beta', 'angle_gamma')
    missing = [f'_cell_{k}' for k in keys if f'_cell_{k}' not in tags]
    if missing:
        raise AgentError(f'{path}: cell parameters missing: {", ".join(missing)}.', stage='input')
    p = [_cif_number(tags[f'_cell_{k}']) for k in keys]
    M = cell_from_parameters(*p)
    ops, sites = [], None
    for head, rows in loops:
        key = next((h for h in head if h in ('_symmetry_equiv_pos_as_xyz', '_space_group_symop_operation_xyz')), None)
        if key:
            ops = [_symop(r[head.index(key)]) for r in rows]
        if '_atom_site_fract_x' in head:
            sites = (head, rows)
    if sites is None:
        raise AgentError(f'{path}: no _atom_site_fract_x loop.', stage='input')
    head, rows = sites
    col = {h: head.index(h) for h in head}
    occ = col.get('_atom_site_occupancy')
    dis = col.get('_atom_site_disorder_group')
    partial = [r[0] for r in rows if (occ is not None and r[occ] not in ('.', '?')
                                       and _cif_number(r[occ]) < 0.999)
               or (dis is not None and r[dis] not in ('.', '?'))]
    if partial:
        raise AgentError(f'{path}: {len(partial)} site(s) with partial occupancy or disorder.',
                         stage='input', details=partial[:5], fix='resolve the disorder into one structure.')
    sym = '_atom_site_type_symbol' if '_atom_site_type_symbol' in col else '_atom_site_label'
    ops = ops or [(np.eye(3), np.zeros(3))]
    el, fr = [], []
    for r in rows:
        e = re.match(r'[A-Za-z]+', r[col[sym]]).group(0)
        two = e[:2].capitalize()
        e = two if len(e) > 1 and e[1].islower() and two in RCOV else e[0].upper()
        f0 = np.array([_cif_number(r[col[f'_atom_site_fract_{k}']]) for k in 'xyz'])
        for R, t in ops:
            f = (R @ f0 + t) % 1.0
            d = np.array(fr) - f if fr else np.zeros((0, 3))
            d -= np.round(d)
            if len(d) and np.min(np.linalg.norm(d @ M, axis=1)) < 0.05:
                continue
            el.append(e); fr.append(f)
    return Cell(el, np.array(fr) @ M, M)


XYZ_LAYOUT = ('N\ncomment\nT_a ax ay az\nT_b bx by bz\nT_c cx cy cz\n<N lines: element x y z>')


def read_xyz(path):
    """XYZ with the cell on lines 3-5: T_a, T_b, T_c lattice vectors, then the atoms."""
    lines = open(path).read().splitlines()
    bad = lambda why: AgentError(f'{path}: {why}', stage='input',
                                 fix='expected layout:\n' + XYZ_LAYOUT)
    try:
        n = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise bad('line 1 must hold the number of atoms.') from None
    vec = [l.split() for l in lines[2:5]]
    if [w[0] if w else '' for w in vec] != ['T_a', 'T_b', 'T_c'] or any(len(w) != 4 for w in vec):
        raise bad('lines 3-5 must be the lattice vectors T_a, T_b, T_c, three numbers each.')
    try:
        vectors = np.array([[float(x) for x in w[1:]] for w in vec])
    except ValueError:
        raise bad('a lattice vector line has a non-numeric value.') from None
    if abs(np.linalg.det(vectors)) < 1e-6:
        raise bad('the lattice vectors are linearly dependent.')
    body = lines[5:]
    atoms = [l for l in body if l.strip()]
    if len(atoms) != n:
        raise bad(f'{n} atoms announced on line 1, {len(atoms)} atom lines follow the vectors.')
    el, xyz = [], []
    for k, l in enumerate(atoms):
        w = l.split()
        try:
            if len(w) != 4:
                raise ValueError
            xyz.append([float(x) for x in w[1:4]])
            el.append(re.match(r'[A-Za-z]{1,2}$', w[0]).group(0))
        except (ValueError, AttributeError):
            raise bad(f'atom line {k + 1} is not "element x y z": {l.strip()!r}') from None
    return Cell(el, xyz, vectors)


def read_cell(path):
    """One file with coordinates, elements and cell: PDB (CRYST1), CIF, or XYZ with the cell."""
    path = str(path)
    low = path.lower()
    if low.endswith('.pdb'):
        cell = read_pdb(path)
    elif low.endswith('.cif'):
        cell = read_cif(path)
    elif low.endswith('.xyz'):
        cell = read_xyz(path)
    else:
        raise AgentError(f'{path}: unknown structure format.', stage='input',
                         fix='use .pdb (with CRYST1), .cif, or .xyz with T_a/T_b/T_c on lines 3-5.')
    check_overlaps(cell)
    return cell


def check_overlaps(cell, dmin=0.5):
    fr = cell.frac()
    close = []
    for i in range(cell.n - 1):
        d = fr[i + 1:] - fr[i]
        d -= np.round(d)
        r = np.linalg.norm(d @ cell.M, axis=1)
        close += [(i, i + 1 + int(k), float(r[k])) for k in np.nonzero(r < dmin)[0]]
    if close:
        raise AgentError(f'{len(close)} pair(s) of atoms closer than {dmin} A (duplicate atoms?).',
                         stage='input',
                         details=[f'{cell.el[i]}{i+1} - {cell.el[j]}{j+1}: {r:.3f} A' for i, j, r in close[:5]],
                         fix='remove duplicated atoms (cell images or symmetry copies).')


# --------------------------------------------------------------- cell shape
def smallest_orthorhombic(M, angle_tol=0.1, span=3):
    """Integer matrix T (rows: combinations of a, b, c) whose vectors T @ M are
    mutually orthogonal within angle_tol degrees, with the smallest |det T|;
    among equal volumes, the longest shortest side, then the combination
    closest to the original vectors. None when no such cell exists within
    |n| <= span (e.g. an oblique lattice or an irrational stacking offset)."""
    rng = range(-span, span + 1)
    ints = np.array([(i, j, k) for i in rng for j in rng for k in rng if (i, j, k) != (0, 0, 0)])
    vec = ints @ M
    norm = np.linalg.norm(vec, axis=1)
    cosines = np.abs(vec @ vec.T) / np.outer(norm, norm)
    ortho = cosines <= np.sin(np.radians(angle_tol))
    best = None
    for i in range(len(ints)):
        for j in np.nonzero(ortho[i])[0]:
            if j <= i:
                continue
            for k in np.nonzero(ortho[i] & ortho[j])[0]:
                if k <= j:
                    continue
                T = ints[[i, j, k]]
                det = int(round(np.linalg.det(T)))
                if det == 0:
                    continue
                rows = {tuple(abs(x) for x in r) for r in T}
                keep = 4 * ((1, 0, 0) in rows) + 2 * ((0, 1, 0) in rows) + ((0, 0, 1) in rows)
                key = (abs(det), -round(float(min(norm[[i, j, k]])), 3), -keep,
                       int(np.abs(T).sum()))
                if best is None or key < best[0]:
                    best = (key, T)
    if best is None:
        return None
    T = best[1]
    # order the rows like a, b, c as far as possible, right-handed
    perm = []
    for c in range(3):
        r = max((r for r in range(3) if r not in perm),
                key=lambda r: (abs(T[r, c]), -int(np.abs(T[r]).sum()), -r))
        perm.append(r)
    T = T[perm]
    for r in range(3):
        if T[r, r] < 0 or (T[r, r] == 0 and T[r].sum() < 0):
            T[r] = -T[r]
    if np.linalg.det(T) < 0:
        T[2] = -T[2]
    return T


def to_orthorhombic(cell, *, angle_tol=0.1, strain_tol=0.05):
    """Smallest orthorhombic cell spanned by integer combinations of a, b, c.

    A rectangular cell is kept; a hexagonal layer becomes a x (a + 2b) (twice
    the atoms); a stacking offset that fits a few layers gives a supercell.
    The cell is rotated onto x, y, z and the small residual skew of a nearly
    orthogonal choice is removed by an affine map and reported.
    Returns (new Cell, notes).
    """
    T = smallest_orthorhombic(cell.M, angle_tol)
    (la, lb, lc), (al, be, ga) = cell.lengths_angles()
    if T is None:
        raise AgentError(f'Cell a {la:.3f}, b {lb:.3f}, c {lc:.3f} A, alpha {al:.2f}, beta {be:.2f}, '
                         f'gamma {ga:.2f}: no orthorhombic supercell within three repeats.',
                         stage='input', fix='Dynemol needs an orthorhombic box; this cell would have '
                                            'to be strained (or the stacking offset is not commensurate).')
    det = int(round(abs(np.linalg.det(T))))
    new = T @ cell.M
    inv = np.linalg.inv(new)
    fr0 = cell.frac() % 1.0
    span = int(np.abs(T).sum(axis=0).max()) + 1
    rng = range(-span, span + 1)
    xyz, el = [], []
    for i in rng:
        for j in rng:
            for k in rng:
                f = (fr0 + [i, j, k]) @ cell.M @ inv
                keep = np.all((f >= -1e-7) & (f < 1 - 1e-7), axis=1)
                xyz += list(f[keep]); el += [cell.el[q] for q in np.nonzero(keep)[0]]
    if len(el) != det * cell.n:
        raise RuntimeError(f'internal: {len(el)} atoms in the supercell, expected {det * cell.n}')
    f = np.array(xyz)
    notes = []
    if det == 1 and np.array_equal(np.abs(T), np.eye(3, dtype=int)) and \
            max(abs(al - 90), abs(be - 90), abs(ga - 90)) <= angle_tol:
        notes.append('orthorhombic cell kept')
    else:
        rows = ', '.join(''.join(f'{v:+d}{x}' for v, x in zip(r, 'abc') if v) for r in T)
        notes.append(f'cell (alpha {al:.3f}, beta {be:.3f}, gamma {ga:.3f}) -> orthorhombic '
                     f'({rows}), {det}x atoms')
    # Gram-Schmidt frame: x along new a, y in the (a, b) plane, z normal
    ex = new[0] / np.linalg.norm(new[0])
    ey = new[1] - (new[1] @ ex) * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    R = np.array([ex, ey, ez])
    rot = new @ R.T                       # cell vectors in the new frame (lower triangular)
    L = np.diag(rot).copy()
    off = [rot[1, 0], rot[2, 0], rot[2, 1]]
    worst = max(abs(off[0]) / L[1], abs(off[1]) / L[2], abs(off[2]) / L[2])
    if worst > strain_tol:
        raise AgentError('Orthorhombic conversion would strain the cell too much.', stage='input')
    if max(abs(x) for x in off) > 1e-6:
        notes.append(f'residual skew up to {max(abs(x) for x in off):.4f} A '
                     f'({degrees(np.arctan(worst)):.3f} deg) removed')
    return Cell(el, f * L, np.diag(L)), notes


def to_bondable(cell, width=4.0):
    """Replicate an orthorhombic cell until every side exceeds width
    (bond search by minimum image needs it; stacking repeats can be ~3.4 A)."""
    reps = [int(np.ceil(width / L)) if L <= width else 1 for L in np.diag(cell.M)]
    return replicate(cell, *reps) if reps != [1, 1, 1] else cell


def periodicity(cell, cutoff=None):
    """Periodic flag per axis of an orthorhombic cell, read from the structure.

    An axis is non-periodic only when no bond crosses its boundary and the
    vacuum gap along it is longer than the cutoff (CUTOFF_TARGET, or a longer
    explicit cutoff), so periodic images could not interact. Returns
    (flags, notes).
    """
    big = to_bondable(cell)
    nb = bond_graph(big)
    limit = max(CUTOFF_TARGET, cutoff or 0.)
    flags, notes = [], []
    fr = big.frac()
    for k, axis in enumerate('xyz'):
        L = big.M[k, k]
        crossing = any(s[k] for lst in nb for _, s in lst)
        u = np.sort(fr[:, k] % 1.0)
        gaps = np.diff(np.concatenate([u, [u[0] + 1]])) * L
        gap = float(gaps.max())
        periodic = crossing or gap <= limit
        flags.append(1 if periodic else 0)
        why = ('bonds cross the boundary' if crossing else
               f'largest gap {gap:.2f} A <= {limit:g} A' if periodic else
               f'no bonds across, vacuum gap {gap:.2f} A > {limit:g} A')
        notes.append(f'{axis}: {"periodic" if periodic else "not periodic"} ({why})')
    return tuple(flags), notes


def centre_on_node(cell, periodic=(1, 1, 0)):
    """Dynemol's convention: origin at the box centre. The centroid of a node
    (the largest unit with rings) goes to the origin, coordinates along
    periodic axes are folded into [-L/2, L/2), and non-periodic axes are
    centred at 0. Atom order is kept. Returns (Cell, note)."""
    nb = bond_graph(cell)
    unit, shift, _, ring_units = units(cell, nb)
    size = Counter(unit)
    seed = max(ring_units or size, key=lambda u: (size[u], -u))
    idx = [i for i in range(cell.n) if unit[i] == seed]
    centre = np.mean([cell.xyz[i] + np.array(shift[i]) @ cell.M for i in idx], axis=0)
    xyz = cell.xyz - centre
    L = np.diag(cell.M)
    for k in range(3):
        if periodic[k]:
            xyz[:, k] -= L[k] * np.floor(xyz[:, k] / L[k] + 0.5)
        else:
            # cut in the middle of the vacuum gap, then centre the slab at 0
            u = np.sort(xyz[:, k] % L[k])
            gaps = np.diff(np.concatenate([u, [u[0] + L[k]]]))
            g = int(np.argmax(gaps))
            cut = u[g] + gaps[g] / 2
            xyz[:, k] = (xyz[:, k] - cut) % L[k]
            xyz[:, k] -= (xyz[:, k].max() + xyz[:, k].min()) / 2
    return Cell(cell.el, xyz, cell.M), ('origin at the centre of a node; periodic coordinates in '
                                        '[-L/2, L/2), non-periodic ones centred at 0')


def replicate(cell, nx, ny, nz=1):
    if not cell.is_orthorhombic():
        raise ValueError('replicate() expects an orthorhombic cell')
    shifts = [np.array([i, j, k]) @ cell.M for k in range(nz) for j in range(ny) for i in range(nx)]
    xyz = np.vstack([cell.xyz + s for s in shifts])
    return Cell(cell.el * len(shifts), xyz, cell.M * np.array([nx, ny, nz])[:, None])


CUTOFF_TARGET = 12.0   # A
CUTOFF_FLOOR = 10.0    # A; never shorter
CUTOFF_MARGIN = 0.05   # A below half the shortest periodic side
ALPHA_RC = 3.0         # Wolf damping times cutoff


def replication_for_cutoff(cell, cutoff, periodic=(1, 1, 0)):
    """Smallest (nx, ny, nz) with L/2 - CUTOFF_MARGIN >= cutoff on periodic axes."""
    L = np.diag(cell.M)
    return tuple(int(np.ceil(2 * (cutoff + CUTOFF_MARGIN) / L[k] - 1e-9)) if periodic[k] else 1
                 for k in range(3))


def _allowed_cutoff(L, reps, periodic):
    side = min(L[k] * reps[k] for k in range(3) if periodic[k])
    return float(np.floor((side / 2 - CUTOFF_MARGIN) * 10 + 1e-9) / 10)


def electrostatics_plan(cell, *, cutoff=None, damping=None, supercell=None, periodic=(1, 1, 0)):
    """Replication, cutoff and Wolf damping for an orthorhombic cell.

    Without --cutoff and --supercell: among cutoffs from CUTOFF_TARGET down
    to CUTOFF_FLOOR (0.1 A steps), the one needing the fewest atoms, and
    among those the longest. --cutoff: replicate as needed. --supercell:
    the longest cutoff it allows, at most CUTOFF_TARGET. Without
    --damping-wolf the damping is ALPHA_RC / cutoff.
    Returns (reps, cutoff, damping, notes).
    """
    L = np.diag(cell.M)
    if not any(periodic):
        raise AgentError('The structure is not periodic along any axis.', stage='input')
    notes = []
    if supercell:
        reps = tuple(int(x) for x in supercell) + (1,) * (3 - len(supercell))
        if cutoff is None:
            allowed = _allowed_cutoff(L, reps, periodic)
            if allowed < CUTOFF_FLOOR:
                raise AgentError(f'--supercell {" ".join(map(str, reps[:len(supercell)]))} allows at most '
                                 f'a {allowed:g} A cutoff, below the {CUTOFF_FLOOR:g} A floor.',
                                 stage='input', fix='use a larger --supercell, or give --cutoff explicitly.')
            cutoff = min(CUTOFF_TARGET, allowed)
            notes.append(f'cutoff {cutoff:g} A (longest the --supercell allows, at most {CUTOFF_TARGET:g})')
        else:
            notes.append(f'cutoff {cutoff:g} A (given)')
    elif cutoff is not None:
        reps = replication_for_cutoff(cell, cutoff, periodic)
        notes.append(f'cutoff {cutoff:g} A (given)')
    else:
        options = []
        for tenth in range(int(CUTOFF_TARGET * 10), int(CUTOFF_FLOOR * 10) - 1, -1):
            c = tenth / 10
            r = replication_for_cutoff(cell, c, periodic)
            options.append((int(np.prod(r)), -c, r))
        n, negc, reps = min(options)
        cutoff = -negc
        notes.append(f'cutoff {cutoff:g} A (fewest atoms for a cutoff in '
                     f'{CUTOFF_FLOOR:g}-{CUTOFF_TARGET:g} A, then the longest)')
    if damping is None:
        damping = round(ALPHA_RC / cutoff, 3)
        notes.append(f'damping {damping:g} 1/A (alpha*Rc = {ALPHA_RC:g})')
    else:
        notes.append(f'damping {damping:g} 1/A (given)')
    return reps, float(cutoff), damping, notes


# -------------------------------------------------------------- bond graph
def bond_graph(cell, scale=1.2):
    """Periodic bonds: nb[i] = list of (j, image) with r_j + image @ M bonded to r_i."""
    fr = cell.frac()
    n = cell.n
    r = np.array([RCOV[e] for e in cell.el])
    vol = abs(np.linalg.det(cell.M))
    widths = [vol / np.linalg.norm(np.cross(cell.M[(k + 1) % 3], cell.M[(k + 2) % 3])) for k in range(3)]
    if min(widths) <= 2 * scale * 2 * r.max():
        raise AgentError(f'Cell widths {np.round(widths, 2).tolist()} A are too small for a '
                         'minimum-image bond search.', stage='framework',
                         fix='replicate the cell before building the bond graph.')
    nb = [[] for _ in range(n)]
    for i in range(n):
        d = fr[i + 1:] - fr[i]
        img = -np.round(d)
        dist = np.linalg.norm((d + img) @ cell.M, axis=1)
        for k in np.nonzero(dist < scale * (r[i] + r[i + 1:]))[0]:
            j, s = i + 1 + int(k), tuple(int(x) for x in img[k])
            nb[i].append((j, s))
            nb[j].append((i, tuple(-x for x in s)))
    return nb


def neighbours(nb, i):
    return [j for j, _ in nb[i]]


def symmetry_classes(el, nb):
    """Weisfeiler-Lehman refinement of the periodic bond graph."""
    lab = [f'{e}{len(nb[i])}' for i, e in enumerate(el)]
    while True:
        sig = [lab[i] + '|' + ','.join(sorted(lab[j] for j, _ in nb[i])) for i in range(len(el))]
        idx = {s: k for k, s in enumerate(sorted(set(sig)))}
        new = [str(idx[s]) for s in sig]
        done = len(set(new)) == len(set(lab))
        lab = new
        if done:
            return [int(x) for x in lab]


def check_valence(cell, nb):
    expected = {'H': (1,), 'C': (2, 3, 4), 'N': (1, 2, 3), 'O': (1, 2), 'B': (3,), 'F': (1,),
                'S': (2, 3, 4), 'P': (3, 4), 'Si': (4,), 'Cl': (1,), 'Br': (1,)}
    bad = [f'{cell.el[i]}{i+1} has {len(nb[i])} neighbours' for i in range(cell.n)
           if len(nb[i]) not in expected[cell.el[i]]]
    if bad:
        if 'H' not in cell.el:
            fix = 'the structure has no hydrogen atoms; add them (X-ray structures often omit them).'
        else:
            fix = ('check that the coordinates match the cell: for PDB, a along x and b in the '
                   'xy plane (the CRYST1 convention); broken bonds at the cell boundary point there.')
        raise AgentError('Unusual coordination in the periodic bond graph.', stage='input',
                         details=bad[:10], fix=fix)


# --------------------------------------------------------------- fragment
def _small_ring_bonds(nb):
    """Bonds (i, j, image) that lie on a ring of at most SMALL_RING atoms."""
    ring = set()
    for i, lst in enumerate(nb):
        for j, s in lst:
            if (j, i, tuple(-x for x in s)) in ring or (i, j, s) in ring:
                continue
            # shortest path from (j, s) back to (i, 0) without this bond
            start, goal = (j, s), (i, (0, 0, 0))
            seen, q, found = {start: 0}, deque([start]), False
            while q and not found:
                a, sa = q.popleft()
                if seen[(a, sa)] >= SMALL_RING - 1:
                    continue
                for b, sb in nb[a]:
                    node = (b, tuple(x + y for x, y in zip(sa, sb)))
                    if (a, sa) == start and node == goal:
                        continue
                    if node == goal:
                        found = True
                        break
                    if node not in seen:
                        seen[node] = seen[(a, sa)] + 1
                        q.append(node)
            if found:
                ring.add((i, j, s))
    return ring


def units(cell, nb):
    """Split the framework into units joined by cuttable single bonds.

    A bond is cuttable when it joins a ring atom to a heavy atom outside that
    ring system (aryl-imine, aryl-aryl, aryl-amine ... links) and is single in
    the cell's bond-order structure: an exocyclic double bond (the ring C=CH and
    C=O of a keto-enamine) joins its atom to the ring system and is never cut,
    since an H cap cannot replace half of a double bond; the cut moves out to
    the next single bond. Returns
    (unit per atom, atom image relative to its unit root, cuttable bonds
    (i, j, image), units that contain ring atoms).
    """
    ring = _small_ring_bonds(nb)
    parent = list(range(cell.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    in_ring = set()
    for i, j, _ in ring:
        parent[find(i)] = find(j)
        in_ring |= {i, j}
    system = [find(i) if i in in_ring else None for i in range(cell.n)]
    pairs = periodic_bonds(nb)
    try:
        multiple = {p for p, c in zip(pairs, bond_codes(cell.el, pairs)) if c in (2, 3)}
    except ValueError:              # no closed-shell structure: the fragment check reports it
        multiple = set()
    grown = True                    # atoms double-bonded to a ring system join it (ring C=CH, C=O)
    while grown:
        grown = False
        for i, j in multiple:
            for a, b in ((i, j), (j, i)):
                if system[a] is not None and system[b] is None:
                    system[b], grown = system[a], True
    cut = set()
    for i in range(cell.n):
        for j, s in nb[i]:
            if cell.el[i] == 'H' or cell.el[j] == 'H':
                continue
            if (i, j, s) in ring or (j, i, tuple(-x for x in s)) in ring:
                continue
            if (system[i] is not None or system[j] is not None) and system[i] != system[j] \
                    and tuple(sorted((i, j))) not in multiple:
                cut.add((i, j, s))
    # units = components without the cut bonds; each must be finite
    unit, shift = [-1] * cell.n, [None] * cell.n
    k = 0
    for root in range(cell.n):
        if unit[root] >= 0:
            continue
        unit[root], shift[root] = k, (0, 0, 0)
        q = deque([root])
        while q:
            a = q.popleft()
            for b, s in nb[a]:
                if (a, b, s) in cut:
                    continue
                sb = tuple(x + y for x, y in zip(shift[a], s))
                if unit[b] < 0:
                    unit[b], shift[b] = k, sb
                    q.append(b)
                elif shift[b] != sb:
                    raise AgentError('The framework has no cuttable single bond between ring '
                                     'systems: a unit wraps around the periodic cell.',
                                     stage='framework',
                                     fix='this framework needs a hand-made fragment.')
        k += 1
    return unit, shift, cut, {unit[i] for i in in_ring}


def cut_fragment(cell, nb, classes, *, cap_shell=CAP_SHELL, max_atoms=MAX_FRAGMENT, seed=None):
    """Grow an H-capped fragment by whole units until every class is
    represented by an atom more than cap_shell bonds from every cap.

    Returns a dict: el, xyz, origin (cell atom or None for caps),
    capdist, bonds, caps.
    """
    unit, shift, cut, ring_units = units(cell, nb)
    members = defaultdict(list)
    for i, u in enumerate(unit):
        members[u].append(i)
    if seed is None:   # the largest unit containing ring atoms: a node
        seed = max(members, key=lambda u: (len(members[u]), -u))
    M = cell.M

    def image_of(i, S):            # atom i when its unit's root is at image S
        return tuple(x + y for x, y in zip(S, shift[i]))

    def unit_neighbours(u, S):
        out = set()
        for i in members[u]:
            si = image_of(i, S)
            for j, s in nb[i]:
                if (i, j, s) in cut:
                    sj = tuple(a + b for a, b in zip(si, s))
                    out.add((unit[j], tuple(a - b for a, b in zip(sj, shift[j]))))
        return out

    def pendant(u):
        return len({unit[j] for i in members[u] for j, s in nb[i] if (i, j, s) in cut}) == 1 \
            and len(unit_neighbours(u, (0, 0, 0))) == 1

    chosen = {(seed, (0, 0, 0))}
    frontier = [(seed, (0, 0, 0))]
    while True:
        # Pendant units come with their parent, and so do the chains (units
        # without rings) next to a ring unit: caps then sit on chain atoms
        # (-N=CH2, -CH=NH ...) and no ring loses a substituent.
        for node in list(chosen):
            for v in unit_neighbours(*node):
                if v not in chosen and (pendant(v[0]) or
                                        (node[0] in ring_units and v[0] not in ring_units)):
                    chosen.add(v)
                    if v[0] not in ring_units:
                        frontier.append(v)
        frag = _assemble(cell, nb, cut, unit, shift, members, chosen, image_of)
        far = {classes[o] for o, d in zip(frag['origin'], frag['capdist'])
               if o is not None and d > cap_shell}
        missing = set(classes) - far
        if not missing:
            return frag
        if len(frag['el']) > max_atoms:
            raise AgentError(f'The fragment reached {len(frag["el"])} atoms and still misses '
                             f'{len(missing)} symmetry class(es) far from the caps.',
                             stage='framework', fix='this framework needs a hand-made fragment.')
        nxt = []
        for node in frontier:
            for v in unit_neighbours(*node):
                if v not in chosen:
                    chosen.add(v)
                    nxt.append(v)
        if not nxt:
            raise AgentError('Fragment growth stopped: no more units.', stage='framework')
        frontier = nxt


def _assemble(cell, nb, cut, unit, shift, members, chosen, image_of):
    M = cell.M
    atoms = {}                      # (cell atom, image) -> fragment index
    el, xyz, origin = [], [], []
    for u, S in sorted(chosen):
        for i in members[u]:
            key = (i, image_of(i, S))
            if key in atoms:
                continue
            atoms[key] = len(el)
            el.append(cell.el[i]); origin.append(i)
            xyz.append(cell.xyz[i] + np.array(key[1]) @ M)
    bonds, caps = set(), []
    for (i, si), a in list(atoms.items()):
        for j, s in nb[i]:
            key = (j, tuple(x + y for x, y in zip(si, s)))
            if key in atoms:
                bonds.add(tuple(sorted((a, atoms[key]))))
            else:
                if (i, j, s) not in cut:
                    raise RuntimeError('internal: a unit was split')
                v = cell.xyz[j] + np.array(key[1]) @ M - xyz[a]
                caps.append((a, xyz[a] + v / np.linalg.norm(v) * XH[cell.el[i]]))
    for a, p in caps:
        bonds.add((a, len(el)))
        el.append('H'); origin.append(None); xyz.append(p)
    adj = defaultdict(list)
    for a, b in bonds:
        adj[a].append(b); adj[b].append(a)
    start = [k for k, o in enumerate(origin) if o is None]
    dist = {k: 0 for k in start}
    q = deque(start)
    while q:
        a = q.popleft()
        for b in adj[a]:
            if b not in dist:
                dist[b] = dist[a] + 1
                q.append(b)
    return {'el': el, 'xyz': np.array(xyz), 'origin': origin,
            'capdist': [dist.get(k, 99) for k in range(len(el))],
            'bonds': sorted(bonds), 'caps': len(caps)}


def follow(reference, xyz):
    """`reference` with its atoms moved to `xyz` (a later frame of the same cell),
    each by the minimum image of its displacement, so that the bond graph and
    its image shifts stay valid (no folding)."""
    xyz = np.asarray(xyz, float)
    if xyz.shape != reference.xyz.shape:
        raise ValueError(f'{len(xyz)} atoms, the cell has {reference.n}')
    box = np.diag(reference.M)
    d = xyz - reference.xyz
    d -= box * np.round(d / box)
    return Cell(reference.el, reference.xyz + d, reference.M)


def fold(cell, periodic):
    """Periodic coordinates into [-L/2, L/2); non-periodic ones unchanged."""
    box = np.diag(cell.M)
    xyz = cell.xyz.copy()
    for k in range(3):
        if periodic[k]:
            xyz[:, k] -= box[k] * np.floor(xyz[:, k] / box[k] + 0.5)
    return Cell(cell.el, xyz, cell.M)


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - b0 @ b1 * b1, b2 - b2 @ b1 * b1
    return degrees(atan2(np.cross(b1, v) @ w, v @ w))


def _angle(p0, p1, p2):
    u, v = p0 - p1, p2 - p1
    return degrees(acos(max(-1., min(1., u @ v / (np.linalg.norm(u) * np.linalg.norm(v))))))


LINEAR_DEG = 170.


def torsion_change(a, b, nb):
    """Largest change of a heavy-atom dihedral i-j-k-l between cells a and b (same
    atoms, followed positions). Dihedrals with a nearly linear angle (above
    LINEAR_DEG in either cell: nitriles, alkynes) are not defined and are skipped.
    Returns (degrees, (i, j, k, l)) or (0, None)."""
    box = np.diag(a.M)
    best = (0., None)
    for j in range(a.n):
        for k, sk in nb[j]:
            if j > k or 'H' in (a.el[j], a.el[k]):
                continue
            for i, si in nb[j]:
                if i == k or a.el[i] == 'H':
                    continue
                for l, sl in nb[k]:
                    if l == j or a.el[l] == 'H':
                        continue
                    phi, ok = [], True
                    for c in (a, b):
                        pj = c.xyz[j]
                        pk = c.xyz[k] + np.array(sk) * box
                        pi = c.xyz[i] + np.array(si) * box
                        pl = pk + (c.xyz[l] + np.array(sl) * box - c.xyz[k])
                        if max(_angle(pi, pj, pk), _angle(pj, pk, pl)) > LINEAR_DEG:
                            ok = False
                            break
                        phi.append(_dihedral(pi, pj, pk, pl))
                    if not ok:
                        continue
                    d = abs((phi[1] - phi[0] + 180.) % 360. - 180.)
                    if d > best[0]:
                        best = (d, (i, j, k, l))
    return best


def local_change(a, b, nb):
    """Largest change between cells a and b (same atoms, followed positions) of
    what the charges depend on: bond lengths (A), bond angles (deg) and heavy-atom
    torsions (deg, near-linear ones skipped). A rigid motion or a long-wavelength
    bend of a sheet changes none of them much."""
    box = np.diag(a.M)

    def vec(c, i, j, s):
        return c.xyz[j] + np.array(s) * box - c.xyz[i]
    bond = angle = 0.
    for i in range(a.n):
        for j, s in nb[i]:
            if i < j:
                bond = max(bond, abs(np.linalg.norm(vec(b, i, j, s)) - np.linalg.norm(vec(a, i, j, s))))
        for x, (j, sj) in enumerate(nb[i]):
            for k, sk in nb[i][x + 1:]:
                th = []
                for c in (a, b):
                    u, v = vec(c, i, j, sj), vec(c, i, k, sk)
                    th.append(degrees(acos(max(-1., min(1., u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))))))
                angle = max(angle, abs(th[1] - th[0]))
    return dict(bond_A=float(bond), angle_deg=float(angle), torsion_deg=float(torsion_change(a, b, nb)[0]))


def heavy_bond_change(a, b, nb):
    """rms and largest change (A) of the heavy-atom bond lengths from cell a to
    cell b (same atoms, followed positions). A DFT-relaxed input changes by about
    0.01 A rms on relaxing in GAFF2; an idealized one (a CIF) by several times that."""
    box = np.diag(a.M)
    d = []
    for i in range(a.n):
        for j, s in nb[i]:
            if i < j and a.el[i] != 'H' and a.el[j] != 'H':
                r = [np.linalg.norm(c.xyz[j] + np.array(s) * box - c.xyz[i]) for c in (a, b)]
                d.append(r[1] - r[0])
    d = np.array(d) if d else np.zeros(1)
    return dict(rms_A=float(np.sqrt(np.mean(d**2))), max_A=float(np.abs(d).max()))


LAYER_WAVE_NOTE_A = 0.5      # amplitude of the single best wave above which a NOTE is written


def layer_wave(cell, periodic, kmax=3):
    """Out-of-plane wave of a layer (exactly two periodic axes; the third is the height): the
    heights of the heavy atoms from their mean, and the single plane wave with an integer wave
    vector in the box (up to kmax per axis) that explains most of them. Ring twists scatter the
    heights but fit no single wave; a bent sheet does. None unless the cell is a layer."""
    if sum(bool(p) for p in periodic) != 2:
        return None
    h = next(k for k in range(3) if not periodic[k])
    a, b = (k for k in range(3) if periodic[k])
    heavy = np.array([e != 'H' for e in cell.el])
    X = cell.xyz[heavy]
    z = X[:, h] - X[:, h].mean()
    L = np.diag(cell.M)
    ss = float(z @ z)
    best = (0.0, None, 0.0, None)              # share, wave vector, amplitude, wavelength
    if ss > 1e-12:
        for ka in range(kmax + 1):
            for kb in range(-kmax, kmax + 1):
                if (ka, kb) <= (0, 0):         # one of each pair k, -k
                    continue
                ph = 2 * np.pi * (ka * X[:, a] / L[a] + kb * X[:, b] / L[b])
                A = np.c_[np.cos(ph), np.sin(ph)]
                c, *_ = np.linalg.lstsq(A, z, rcond=None)
                share = 1 - float(np.sum((z - A @ c) ** 2)) / ss
                if share > best[0]:
                    best = (share, [ka, kb], float(np.hypot(*c)), float(1 / np.hypot(ka / L[a], kb / L[b])))
    share, k, amp, lam = best
    return dict(height_rms_A=float(np.sqrt(np.mean(z * z))), height_range_A=float(np.ptp(z)),
                amplitude_A=amp, wavelength_A=lam, share=share, wave_vector=k,
                axes=''.join('xyz'[i] for i in (a, b)), note_above_A=LAYER_WAVE_NOTE_A)


def expand_cell(cell, percent):
    """The cell with its a and b vectors, and the atoms with them (same fractional coordinates),
    scaled by 1 + percent/100; c unchanged. For checking whether a layer wave comes from a cell
    slightly smaller than the force field's lattice."""
    M = cell.M.copy()
    M[:2] *= 1 + percent / 100
    return Cell(cell.el, cell.frac() @ M, M)


def small_rings(cell, nb, sizes=(5, 6)):
    """Rings of heavy atoms with the given sizes, each as [(atom, image), ...]
    with images relative to its first atom; one entry per ring."""
    rings, seen = [], set()

    def walk(path):
        a, sa = path[-1]
        for b, sb in nb[a]:
            if cell.el[b] == 'H':
                continue
            node = (b, tuple(x + y for x, y in zip(sa, sb)))
            if node == path[0] and len(path) in sizes:
                key = frozenset(x for x, _ in path)
                if key not in seen:
                    seen.add(key)
                    rings.append(list(path))
            elif len(path) < max(sizes) and node not in path and b > path[0][0]:
                walk(path + [node])
    for i in range(cell.n):
        if cell.el[i] != 'H':
            walk([(i, (0, 0, 0))])
    return rings


def ring_tilt_change(a, b, nb):
    """Largest angle between a ring's plane in cell a and in cell b (same atoms,
    followed positions): a ring rotation or tilt, whatever the linkage.
    Returns (degrees, ring atoms) or (0, None)."""
    box = np.diag(a.M)
    best = (0., None)
    for ring in small_rings(a, nb):
        normals = []
        for c in (a, b):
            p = np.array([c.xyz[x] + np.array(s) * box for x, s in ring])
            normals.append(np.linalg.svd(p - p.mean(axis=0))[2][2])
        angle = degrees(acos(min(1., abs(float(normals[0] @ normals[1])))))
        if angle > best[0]:
            best = (angle, [x for x, _ in ring])
    return best


KB = 1.380649e-23        # J/K
AMU = 1.66053906660e-27  # kg


def maxwell_boltzmann(el, temperature, seed):
    """Velocities in m/s (Dynemol's velocity_MM.inpt unit) at exactly
    temperature with 3N - 3 degrees of freedom and no net momentum."""
    from .framework_prepare import MASS
    m = np.array([MASS[e] for e in el]) * AMU
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(len(el), 3)) * np.sqrt(KB * temperature / m)[:, None]
    v -= (m[:, None] * v).sum(axis=0) / m.sum()
    t_now = (m[:, None] * v ** 2).sum() / ((3 * len(el) - 3) * KB)
    return v * np.sqrt(temperature / t_now)


def electron_count(el):
    return sum(Z[e] for e in el)


# ------------------------------------------------------------- mol2 and PDB
def atom_names(el):
    digits = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    cnt, out = Counter(), []
    for e in el:
        k = cnt[e]; cnt[e] += 1
        s = ''
        for _ in range(4 - len(e)):
            k, r = divmod(k, 36); s = digits[r] + s
        out.append(e + s)
    return out


VALENCE = {'H': 1, 'B': 3, 'C': 4, 'N': 3, 'O': 2, 'S': 2, 'F': 1, 'Cl': 1, 'Br': 1, 'I': 1}


RING_SEARCH_MAX = 12        # rings per fused cluster searched exhaustively (3^12 phase choices)


def choose_ring_phases(rings, need, mate):
    """Pre-assign the double bonds of six-membered rings so that as many rings as
    possible alternate fully (aromatic). Each ring of conjugated atoms has two
    phases; fused rings share atoms, so a phase in one ring constrains its
    neighbours (naphthalene: both rings alternate only with the shared bond
    double). Within each cluster of fused rings all phase choices are searched
    (up to RING_SEARCH_MAX rings; larger clusters, greedily), keeping the
    largest set of rings that is consistent. Fills `mate`."""
    options = []
    for cyc in rings:
        if all(a in need for a in cyc):
            options.append([{cyc[(st + 2 * j) % 6]: cyc[(st + 2 * j + 1) % 6] for j in range(3)}
                            for st in (0, 1)])
        else:
            options.append([])
    for d in options:                      # make each phase symmetric: a->b and b->a
        for ph in d:
            ph.update({b: a for a, b in list(ph.items())})
    # clusters of rings sharing atoms
    owner = defaultdict(list)
    for k, cyc in enumerate(rings):
        if options[k]:
            for a in cyc:
                owner[a].append(k)
    seen, clusters = set(), []
    for k in range(len(rings)):
        if options[k] and k not in seen:
            stack, comp = [k], []
            seen.add(k)
            while stack:
                x = stack.pop()
                comp.append(x)
                for a in rings[x]:
                    for y in owner[a]:
                        if y not in seen:
                            seen.add(y)
                            stack.append(y)
            clusters.append(sorted(comp))

    def compatible(m, ph):
        return all(m.get(a, b) == b for a, b in ph.items())
    for comp in clusters:
        if len(comp) <= RING_SEARCH_MAX:
            best = (0, {})

            def search(i, m, count):
                nonlocal best
                if count + (len(comp) - i) <= best[0]:
                    return
                if i == len(comp):
                    best = (count, dict(m))
                    return
                for ph in options[comp[i]]:
                    if compatible(m, ph):
                        search(i + 1, {**m, **ph}, count + 1)
                search(i + 1, m, count)          # this ring not alternating
            search(0, {}, 0)
            chosen = best[1]
        else:
            chosen = {}
            for k in comp:
                for ph in options[k]:
                    if compatible(chosen, ph):
                        chosen.update(ph)
                        break
        if all(a not in mate for a in chosen):
            mate.update(chosen)


KEKULE_STEPS = 200000       # backtracking budget for one connected group of atoms


def kekule_pairs(free, nb):
    """A perfect pairing of the atoms in `free` (each needs one double bond to a
    neighbour also in `free`), as {a: b, b: a}, or None if there is none. Works on
    any graph, odd rings included (porphyrin pyrroles, five-membered heterocycles):
    each connected group is solved by backtracking, always pairing the atom with
    the fewest free neighbours first, which forces most choices."""
    free = set(free)
    adj = {a: [b for b, _ in nb[a] if b in free] for a in free}
    pairs, seen = {}, set()
    for start in sorted(free):
        if start in seen:
            continue
        group, stack = set(), [start]
        while stack:
            a = stack.pop()
            if a not in group:
                group.add(a)
                stack.extend(adj[a])
        seen |= group
        if len(group) % 2:
            return None
        steps = [0]

        def solve(left):
            if not left:
                return {}
            steps[0] += 1
            if steps[0] > KEKULE_STEPS:
                raise ValueError('Kekule search too long (more than %d steps)' % KEKULE_STEPS)
            u = min(left, key=lambda a: (sum(b in left for b in adj[a]), a))
            for v in sorted((b for b in adj[u] if b in left), key=lambda b: sum(c in left for c in adj[b])):
                sub = solve(left - {u, v})
                if sub is not None:
                    sub[u], sub[v] = v, u
                    return sub
            return None
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, len(group) + 1000))
        try:
            found = solve(frozenset(group))
        finally:
            sys.setrecursionlimit(limit)
        if found is None:
            return None
        pairs.update(found)
    return pairs


def bond_codes(el, bonds):
    """Bond types of a neutral closed-shell molecule from connectivity alone, in
    antechamber's AC codes: 1, 2, 3, and 7/8 for the single/double bonds of
    six-membered rings that alternate fully (aromatic). Each atom gets the
    multiple bonds its valence needs; conjugated atoms get one double bond by a
    matching that fills rings first. Raises ValueError when no such structure
    exists (charged or radical fragments)."""
    n = len(el)
    nb = [[] for _ in range(n)]
    for k, (a, b) in enumerate(bonds):
        nb[a].append((b, k))
        nb[b].append((a, k))
    rem = []
    for i in range(n):
        if el[i] not in VALENCE:
            raise ValueError(f'no valence rule for element {el[i]}')
        d = VALENCE[el[i]] - len(nb[i])
        if d < 0:
            raise ValueError(f'atom {i + 1} ({el[i]}) has {len(nb[i])} bonds, more than its valence')
        rem.append(d)
    order = [1] * len(bonds)

    def add(k, a, b, m):
        order[k] += m
        rem[a] -= m
        rem[b] -= m
    def candidates(a):
        cand = [(b, k) for b, k in nb[a] if rem[b] > 0]
        if not cand:
            raise ValueError(f'atom {a + 1} ({el[a]}) cannot get the multiple bond its valence needs')
        return cand
    while True:            # forced bonds: an atom with one partner left (nitrile N, carbonyl O) first,
        progress = False   # then a triple bond (alkyne), then one extra bond to each partner (allene centre)
        for a in range(n):
            if rem[a] > 0 and len(cand := candidates(a)) == 1:
                b, k = cand[0]
                if rem[b] < rem[a]:
                    raise ValueError(f'atoms {a + 1} and {b + 1}: no consistent bond order')
                add(k, a, b, rem[a])
                progress = True
        if progress:
            continue
        for a in range(n):     # a triple bond with the one partner that also needs two (alkyne C#C)
            if rem[a] >= 2 and len(full := [(b, k) for b, k in candidates(a) if rem[b] >= rem[a]]) == 1:
                b, k = full[0]
                add(k, a, b, rem[a])
                progress = True
                break
        if progress:
            continue
        for a in range(n):
            if rem[a] >= 2 and rem[a] == len(cand := candidates(a)):
                for b, k in cand:
                    add(k, a, b, 1)
                progress = True
                break
        if not progress:
            break
    if any(r > 1 for r in rem):
        raise ValueError('unsupported cumulated multiple bonds')
    need = {i for i in range(n) if rem[i] == 1}
    mate = {}
    rings = []
    def walk(path):
        a = path[-1]
        for b, _ in nb[a]:
            if b == path[0] and len(path) == 6:
                key = frozenset(path)
                if key not in seen:
                    seen.add(key)
                    rings.append(list(path))
            elif len(path) < 6 and b not in path and b > path[0]:
                walk(path + [b])
    seen = set()
    for i in range(n):
        if el[i] != 'H':
            walk([i])
    choose_ring_phases(rings, need, mate)
    rest = kekule_pairs(need - set(mate), nb)
    if rest is None and mate:                  # the ring phases blocked a structure: pair without them
        mate.clear()
        rest = kekule_pairs(set(need), nb)
    if rest is None:
        raise ValueError(f'no Kekule structure: atoms {sorted(i + 1 for i in need)[:6]} ... '
                         'cannot all get a double bond')
    mate.update(rest)
    if any(mate.get(mate[a]) != a for a in mate) or set(mate) != need:
        raise ValueError('internal error: inconsistent Kekule pairing')
    index = {frozenset(b): k for k, b in enumerate(bonds)}
    for a, b in mate.items():
        if a < b:
            order[index[frozenset((a, b))]] += 1
    codes = list(order)
    for cyc in rings:
        ks = [index[frozenset((cyc[j], cyc[(j + 1) % 6]))] for j in range(6)]
        if sum(order[k] == 2 for k in ks) == 3 and all(order[k] in (1, 2) for k in ks):
            for k in ks:
                codes[k] = 8 if order[k] == 2 else 7
    return codes


def read_ac_bonds(path, bonds):
    """antechamber's bond types from an AC file, in the order of `bonds`."""
    got = {}
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f and f[0] == 'BOND':
            got[frozenset((int(f[2]) - 1, int(f[3]) - 1))] = int(f[4])
    return [got.get(frozenset(b)) for b in bonds]


def valence_errors(el, bonds, codes):
    """Atoms (1-based) whose bond orders do not add up to their valence; AC codes
    7 and 8 count as single and double. A missing or unknown code is an error."""
    total = [0] * len(el)
    bad = set()
    for (a, b), c in zip(bonds, codes):
        o = {1: 1, 2: 2, 3: 3, 7: 1, 8: 2}.get(c)
        if o is None:
            bad.update((a + 1, b + 1))
            continue
        total[a] += o
        total[b] += o
    return sorted(bad | {i + 1 for i, e in enumerate(el) if total[i] != VALENCE.get(e)})


def set_ac_bonds(src, dst, bonds, codes):
    """Copy an antechamber AC file, replacing its bond types with `codes`
    (bonds as 0-based atom pairs)."""
    want = {frozenset((a + 1, b + 1)): c for (a, b), c in zip(bonds, codes)}
    out, seen = [], 0
    for line in Path(src).read_text().splitlines():
        f = line.split()
        if f and f[0] == 'BOND':
            key = frozenset((int(f[2]), int(f[3])))
            if key not in want:
                raise ValueError(f'{src}: bond {f[2]}-{f[3]} is not in the fragment')
            line = line[:19] + f'{want[key]:5d}' + line[24:]
            seen += 1
        out.append(line)
    if seen != len(bonds):
        raise ValueError(f'{src}: {seen} bonds, the fragment has {len(bonds)}')
    Path(dst).write_text('\n'.join(out) + '\n')


def read_ac_atoms(path):
    """(type, charge) per atom of an antechamber AC file."""
    out = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f and f[0] == 'ATOM':
            out.append((f[-1], float(f[-2])))
    return out


def equalize(el, bonds, charges):
    """Average charges over topologically equivalent atoms of a molecule, as
    antechamber does after am1bcc."""
    nb = [[] for _ in el]
    for a, b in bonds:
        nb[a].append((b, (0, 0, 0)))
        nb[b].append((a, (0, 0, 0)))
    classes = symmetry_classes(el, nb)
    q = np.asarray(charges, float)
    out = q.copy()
    for c in set(classes):
        idx = [i for i, x in enumerate(classes) if x == c]
        out[idx] = q[idx].mean()
    return out


def write_mol2(path, title, resname, el, xyz, types, charges, bonds):
    names = atom_names(el)
    with open(path, 'w') as f:
        f.write(f'@<TRIPOS>MOLECULE\n{title}\n{len(el)} {len(bonds)} 1 0 0\nSMALL\n'
                'USER_CHARGES\n\n@<TRIPOS>ATOM\n')
        for i, (nm, p, t, q) in enumerate(zip(names, xyz, types, charges)):
            f.write(f'{i+1:7d} {nm:<5s}{p[0]:11.4f}{p[1]:11.4f}{p[2]:11.4f} {t:<6s}{1:4d} '
                    f'{resname:<6s}{q:11.6f}\n')
        f.write('@<TRIPOS>BOND\n')
        for k, (a, b) in enumerate(bonds):
            f.write(f'{k+1:7d}{a+1:7d}{b+1:7d} 1\n')
        f.write(f'@<TRIPOS>SUBSTRUCTURE\n     1 {resname:<6s}      1 RESIDUE\n')


def read_mol2_atoms(path):
    out, sec = [], None
    for line in open(path):
        if line.startswith('@<TRIPOS>'):
            sec = line.strip()
        elif sec == '@<TRIPOS>ATOM' and line.split():
            f = line.split()
            out.append((f[1], f[5], float(f[8])))
    return out


def write_pdb(path, cell, resname='COF'):
    L = np.diag(cell.M)
    with open(path, 'w') as f:
        f.write(f'CRYST1{L[0]:9.3f}{L[1]:9.3f}{L[2]:9.3f}{90:7.2f}{90:7.2f}{90:7.2f} P 1           1\n')
        for k, (nm, e, p) in enumerate(zip(atom_names(cell.el), cell.el, cell.xyz)):
            f.write(f'HETATM{k+1:5d} {nm:<4s} {resname:3s} A   1    '
                    f'{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {e:>2s}\n')
        f.write('END\n')


# ----------------------------------------------------------- charge transfer
def transfer(cell, nb, classes, frag, fragment_mol2, *, cap_shell=CAP_SHELL, return_residual=False):
    """GAFF2 types and AM1-BCC charges from the typed fragment to the cell.

    Atoms are matched by order (antechamber keeps it); elements are checked.
    Returns (types, charges, report lines). Raises if a class is only seen
    near a cap.
    """
    typed = read_mol2_atoms(fragment_mol2)
    if len(typed) != len(frag['el']):
        raise AgentError(f'{fragment_mol2}: {len(typed)} atoms, the fragment has {len(frag["el"])}.',
                         stage='framework')
    for (name, _, _), e in zip(typed, frag['el']):
        if re.match(r'[A-Za-z]+?(?=[0-9A-Z]|$)', name).group(0).capitalize() not in (e, e[:1]):
            raise AgentError(f'{fragment_mol2}: atom {name} does not match element {e}; '
                             'the atom order changed.', stage='framework')
    data = defaultdict(list)
    for (_, t, q), o, d in zip(typed, frag['origin'], frag['capdist']):
        if o is not None and d > cap_shell:
            data[classes[o]].append((t, q))
    lines, ctype, cq = [], {}, {}
    for c in sorted(set(classes)):
        if not data.get(c):
            raise AgentError(f'Symmetry class {c} has no fragment atom beyond {cap_shell} bonds '
                             'of a cap.', stage='framework')
        tc = Counter(t for t, _ in data[c])
        qs = np.array([q for _, q in data[c]])
        ctype[c] = tc.most_common(1)[0][0]
        cq[c] = float(qs.mean())
        if len(tc) > 1:
            lines.append(f'NOTE: class {c} has types {dict(tc)}; using {ctype[c]}')
        if qs.max() - qs.min() > 0.02:
            lines.append(f'NOTE: class {c} charges spread {qs.min():+.4f} .. {qs.max():+.4f}')
    copied, unmapped = copy_types(nb, classes, frag, [t for _, t, _ in typed], cap_shell=cap_shell)
    if not unmapped:
        types = copied
        changed = sum(t != ctype[c] for t, c in zip(types, classes))
        if changed:
            lines.append(f'NOTE: GAFF2 types copied per atom from the fragment (antechamber), bond environments '
                         f'included; {changed} atom(s) differ from their class type')
    else:
        types = [ctype[c] for c in classes]
        types, note = pair_types(cell.el, nb, types)
        lines.append(f'NOTE: no per-atom typing of the cell reproduces the bond environments of the fragment '
                     f'({len(unmapped)} atom(s) unsolved); types per class, with paired types from the bond orders')
        if note:
            lines.append(note)
    q = np.array([cq[c] for c in classes])
    resid = float(q.sum())
    q -= resid / len(q)
    q = np.round(q, 6)
    q[np.argmax(np.abs(q))] -= round(float(q.sum()), 6)
    lines.insert(0, f'charge residual before neutralizing: {resid:+.4f} e over {len(q)} atoms '
                    f'({resid/len(q):+.5f} e per atom)')
    return (types, q, lines, resid) if return_residual else (types, q, lines)


TYPE_SEARCH_STEPS = 20000  # backtracking budget for one group of atoms, beyond one assignment per atom


def copy_types(nb, classes, frag, frag_types, *, cap_shell=CAP_SHELL):
    """GAFF2 types per cell atom that reproduce antechamber's typing of the fragment.

    Each atom may take any type that antechamber gave its symmetry class in the
    fragment interior (more than cap_shell bonds from every cap): usually one, two
    for classes whose atoms differ in a paired type (cc/cd, ce/cf, ne/nf, nc/nd).
    The types are chosen so that every bond of the cell, together with the types
    of its two atoms' other neighbours, matches a bond of the fragment interior
    (same classes and types). Every bond, angle, torsion and improper of the cell
    lies in the environment of one of its bonds, so each then has a type
    combination that occurs in the fragment, which GAFF2 or parmchk2's frcmod
    covers. The cell repeats antechamber's own patterns, including where it puts
    the bond on which GAFF2's paired types cannot alternate (porphyrin
    macrocycles). Atoms with a choice are solved by backtracking with forward
    checking, one connected group at a time (atoms within three bonds share a
    torsion, so they constrain each other). Returns (types, unsolved atoms);
    unsolved atoms have type None."""
    n = len(nb)
    adj = [sorted({j for j, _ in nb[i]}) for i in range(n)]
    origin, capd = frag['origin'], frag['capdist']
    fadj = defaultdict(set)
    for x, y in frag['bonds']:
        fadj[x].add(y)
        fadj[y].add(x)
    domain = defaultdict(set)
    for k, o in enumerate(origin):
        if o is not None and capd[k] > cap_shell:
            domain[classes[o]].add(frag_types[k])
    if any(not domain[c] for c in set(classes)):
        return [None] * n, list(range(n))
    found = defaultdict(set)          # (class j, class k) -> {(t_j, t_k, j's other neighbours, k's)}
    for x, y in frag['bonds']:
        if origin[x] is None or origin[y] is None or min(capd[x], capd[y]) <= cap_shell:
            continue                  # (neighbours of atoms beyond the cap shell are never caps)
        for j, k in ((x, y), (y, x)):
            side = [tuple(sorted(Counter((classes[origin[z]], frag_types[z]) for z in fadj[a] if z != b).items()))
                    for a, b in ((j, k), (k, j))]
            found[(classes[origin[j]], classes[origin[k]])].add((frag_types[j], frag_types[k], *side))
    envs = {key: [(tj, tk, Counter(dict(sj)), Counter(dict(sk))) for tj, tk, sj, sk in v]
            for key, v in found.items()}
    types = [next(iter(domain[c])) if len(domain[c]) == 1 else None for c in classes]

    def bond_ok(j, k):
        """Some fragment bond environment agrees with what is assigned around j-k."""
        tj, tk = types[j], types[k]
        aj = Counter((classes[z], types[z]) for z in adj[j] if z != k and types[z] is not None)
        ak = Counter((classes[z], types[z]) for z in adj[k] if z != j and types[z] is not None)
        for fj, fk, nj, nk in envs.get((classes[j], classes[k]), ()):
            if (tj is None or tj == fj) and (tk is None or tk == fk) \
                    and all(nj[key] >= c for key, c in aj.items()) and all(nk[key] >= c for key, c in ak.items()):
                return True
        return False

    def ok_at(i):
        """Every bond whose environment contains atom i is still possible."""
        return all(bond_ok(i, j) and all(bond_ok(j, k) for k in adj[j] if k != i) for j in adj[i])

    def options(i):
        out = []
        for t in sorted(domain[classes[i]]):
            types[i] = t
            if ok_at(i):
                out.append(t)
        types[i] = None
        return out

    def within3(i):
        near = {i}
        for _ in range(3):
            near |= {z for y in near for z in adj[y]}
        return near - {i}
    if not all(bond_ok(j, k) for j in range(n) for k in adj[j] if j < k):
        return [None] * n, list(range(n))  # fixed types already outside the fragment's environments
    free = {i for i in range(n) if types[i] is None}
    near = {i: within3(i) & free for i in free}
    done = set()
    for start in sorted(free):
        if start in done:
            continue
        group, stack = set(), [start]
        done.add(start)
        while stack:
            a = stack.pop()
            group.add(a)
            for b in near[a] - done:
                done.add(b)
                stack.append(b)
        opts = {i: options(i) for i in group}
        budget = [TYPE_SEARCH_STEPS + len(group)]

        def solve(left):
            if not left:
                return True
            i = min(left, key=lambda a: (len(opts[a]), a))
            for t in opts[i]:
                budget[0] -= 1
                if budget[0] < 0:
                    break
                types[i] = t
                affected = near[i] & left
                before = {a: opts[a] for a in affected}
                for a in affected:     # forward checking: the choices left to atoms near i
                    opts[a] = options(a)
                if all(opts[a] for a in affected) and solve(left - {i}):
                    return True
                opts.update(before)
            types[i] = None
            return False
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, len(group) + 1000))
        try:
            solved = all(opts.values()) and solve(frozenset(group))
        finally:
            sys.setrecursionlimit(limit)
        if not solved:
            for i in group:
                types[i] = None
    return types, [i for i in range(n) if types[i] is None]


# GAFF2 paired types: in a conjugated chain a double bond joins an e-like and an
# f-like atom (ce=cf, cf=ne, cc=cd), a single bond two of the same letter.
PAIR_LETTER = {'ce': 0, 'cc': 0, 'ne': 0, 'nc': 0, 'cf': 1, 'cd': 1, 'nf': 1, 'nd': 1}
PAIR_FLIP = {'ce': 'cf', 'cf': 'ce', 'cc': 'cd', 'cd': 'cc', 'ne': 'nf', 'nf': 'ne', 'nc': 'nd', 'nd': 'nc'}


def pair_types(el, nb, types):
    """Set the paired GAFF2 types (ce/cf, cc/cd, ne/nf, nc/nd) per atom from the
    cell's own bond orders: per-class typing gives symmetry-equivalent atoms one
    type, which is wrong when a double bond joins two of them (the C=C of a
    tetraphenylethylene core: ce-ce is GAFF2's conjugated single bond). Each
    conjugated chain is walked from one atom, changing letter across a double
    bond and keeping it across a single one; the two colourings of a chain are
    mirror images with the same GAFF2 parameters. Returns (types, note)."""
    pairs = periodic_bonds(nb)
    if len({frozenset(p) for p in pairs}) != len(pairs):
        return types, 'NOTE: two atoms bonded through two images; paired types left per class'
    try:
        codes = bond_codes(el, [tuple(p) for p in pairs])
    except ValueError as exc:
        return types, f'WARNING: no bond-order structure for the cell ({exc}); paired types left per class'
    order = {}
    for (a, b), c in zip(pairs, codes):
        order[(a, b)] = order[(b, a)] = 2 if c in (2, 8) else 1 if c in (1, 7) else 3
    out = list(types)
    letter = {}
    for start in range(len(el)):
        if out[start] not in PAIR_LETTER or start in letter:
            continue
        letter[start] = PAIR_LETTER[out[start]]
        stack = [start]
        while stack:
            a = stack.pop()
            for b, _ in nb[a]:
                if out[b] not in PAIR_LETTER or order[(a, b)] == 3:
                    continue
                want = letter[a] ^ (order[(a, b)] == 2)
                if b in letter:
                    if letter[b] != want:
                        return types, ('WARNING: conjugated chain with an odd cycle; paired types left per class')
                    continue
                letter[b] = want
                stack.append(b)
    changed = 0
    for i, l in letter.items():
        if PAIR_LETTER[out[i]] != l:
            out[i] = PAIR_FLIP[out[i]]
            changed += 1
    return out, (f'NOTE: paired types (ce/cf, cc/cd, ne/nf, nc/nd) set per atom from the bond orders; '
                 f'{changed} atom(s) changed from their class type') if changed else ''


def paired_type_breaks(types, bonds):
    """Atoms whose GAFF2 paired types give them two double bonds: an f-like neighbour of an
    e-like atom, or the reverse, marks a double bond, so two such neighbours mean the pattern
    breaks there. Round a porphyrin ring it cannot alternate everywhere and antechamber breaks it
    at one meso carbon; the torsions about the bonds there may then take terms of the wrong bond
    order. Returns [(atom, type, [(neighbour, type), ...])], atoms 0-based."""
    nb = defaultdict(set)
    for i, j in bonds:
        nb[i].add(j)
        nb[j].add(i)
    out = []
    for i, t in enumerate(types):
        if t not in PAIR_LETTER:
            continue
        dbl = sorted(k for k in nb[i] if types[k] in PAIR_LETTER and PAIR_LETTER[types[k]] != PAIR_LETTER[t])
        if len(dbl) > 1:
            out.append((i, t, [(k, types[k]) for k in dbl]))
    return out


def bonded_terms(n, bonds, types):
    """Type combinations of the bonds, angles, torsions and impropers of a molecule or
    cell, as {'bond': set, 'angle': set, 'torsion': set, 'improper': set}."""
    adj = [set() for _ in range(n)]
    for a, b in bonds:
        adj[a].add(b)
        adj[b].add(a)
    t = types
    out = {'bond': set(), 'angle': set(), 'torsion': set(), 'improper': set()}
    for a, b in bonds:
        out['bond'].add(tuple(sorted((t[a], t[b]))))
    for j in range(n):
        nj = sorted(adj[j])
        for x in range(len(nj)):
            for y in range(x + 1, len(nj)):
                key = (t[nj[x]], t[j], t[nj[y]])
                out['angle'].add(min(key, key[::-1]))
        if len(nj) == 3:
            out['improper'].add((t[j],) + tuple(sorted(t[z] for z in nj)))
        for k in nj:
            if j < k:
                for i in adj[j] - {k}:
                    for l in adj[k] - {j, i}:
                        key = (t[i], t[j], t[k], t[l])
                        out['torsion'].add(min(key, key[::-1]))
    return out


def term_coverage(cell_bonds, cell_types, frag_bonds, frag_types):
    """Bonded-term type combinations of the cell that the fragment does not contain.
    The fragment's terms all have parameters (GAFF2, or parmchk2's frcmod); the cell's
    are only guaranteed to when they occur in the fragment. Returns text lines."""
    cell = bonded_terms(len(cell_types), cell_bonds, cell_types)
    frag = bonded_terms(len(frag_types), frag_bonds, frag_types)
    return [f'{kind} {"-".join(key)} is in the cell but not in the fragment'
            for kind in ('bond', 'angle', 'torsion', 'improper') for key in sorted(cell[kind] - frag[kind])]


def periodic_bonds(nb):
    return sorted({tuple(sorted((i, j))) for i in range(len(nb)) for j, _ in nb[i]})


def leap_input(mol2, frcmod, box, prmtop='cof.prmtop', inpcrd='cof.inpcrd', resname='COF'):
    return (f'source leaprc.gaff2\nloadamberparams {frcmod}\n{resname} = loadmol2 {mol2}\n'
            f'set {resname} box {{ {box[0]:.4f} {box[1]:.4f} {box[2]:.4f} }}\n'
            f'saveamberparm {resname} {prmtop} {inpcrd}\nquit\n')


# ------------------------------------------------------------- consistency checks
def _pair(ci, ti, cj, tj):
    """Bond key independent of the atom order: ((class, type), (class, type)) sorted."""
    return tuple(sorted(((ci, ti), (cj, tj))))


def type_pair_check(classes, types, bonds, frag, fragment_mol2, *, cap_shell=CAP_SHELL):
    """Every cell bond's (class, GAFF2 type) pair must occur among the fragment's
    interior bonds (both atoms beyond cap_shell). GAFF2's paired types (ce/cf,
    cc/cd, ne/nf, nc/nd) encode bond order, so a pair the fragment never shows
    would give a bond the wrong parameters. Returns the mismatches as text."""
    typed = read_mol2_atoms(fragment_mol2)
    origin, capd = frag['origin'], frag['capdist']
    seen = {}
    for a, b in frag['bonds']:
        if origin[a] is None or origin[b] is None or min(capd[a], capd[b]) <= cap_shell:
            continue
        ca, cb = classes[origin[a]], classes[origin[b]]
        seen.setdefault(tuple(sorted((ca, cb))), set()).add(_pair(ca, typed[a][1], cb, typed[b][1]))
    missing = {}
    for i, j in bonds:
        ci, cj = classes[i], classes[j]
        key, pair = tuple(sorted((ci, cj))), _pair(ci, types[i], cj, types[j])
        if key not in seen:
            missing.setdefault(('no interior bond for classes', key), 0)
            missing[('no interior bond for classes', key)] += 1
        elif pair not in seen[key]:
            missing.setdefault(('type pair', pair), 0)
            missing[('type pair', pair)] += 1
    out = []
    for (kind, what), n in sorted(missing.items(), key=str):
        if kind == 'type pair':
            (c1, t1), (c2, t2) = what
            out.append(f'{n} bond(s) {t1}-{t2} (classes {c1}-{c2}) never occur in the fragment interior')
        else:
            out.append(f'{n} bond(s) between classes {what[0]}-{what[1]}: none in the fragment interior')
    return out


def read_prmtop(path):
    """The few prmtop sections the checks need (no ParmEd)."""
    text = Path(path).read_text()
    heads = {m.group(1): m for m in re.finditer(r'%FLAG (\S+)\s*\n%FORMAT\((\d+)([aAiIeE])(\d+)', text)}

    def flag(name):
        m = heads[name]
        body = text[m.end():].split('\n', 1)[1].split('%FLAG', 1)[0]
        w, kind = int(m.group(4)), m.group(3).lower()
        cells = [line[k:k + w] for line in body.splitlines() for k in range(0, len(line), w)
                 if line[k:k + w].strip()]
        return [c.strip() for c in cells] if kind == 'a' else \
            [int(c) for c in cells] if kind == 'i' else [float(c) for c in cells]
    bonds = []
    for name in ('BONDS_INC_HYDROGEN', 'BONDS_WITHOUT_HYDROGEN'):
        v = flag(name)
        bonds += [(v[k] // 3, v[k + 1] // 3, v[k + 2] - 1) for k in range(0, len(v), 3)]
    types = flag('AMBER_ATOM_TYPE')
    terms = {('BOND', tuple(types[i] for i in (a, b))) for a, b, _ in bonds}
    for name in ('ANGLES_INC_HYDROGEN', 'ANGLES_WITHOUT_HYDROGEN'):
        v = flag(name)
        terms |= {('ANGLE', tuple(types[abs(v[k + m]) // 3] for m in range(3))) for k in range(0, len(v), 4)}
    for name in ('DIHEDRALS_INC_HYDROGEN', 'DIHEDRALS_WITHOUT_HYDROGEN'):
        v = flag(name)
        for k in range(0, len(v), 5):
            quad = tuple(types[abs(v[k + m]) // 3] for m in range(4))
            terms.add(('IMPROPER' if v[k + 3] < 0 else 'DIHE', quad))
    return dict(types=types, bonds=bonds, terms=terms,
                k=flag('BOND_FORCE_CONSTANT'), r0=flag('BOND_EQUIL_VALUE'))


def term_used(term, section, terms):
    """Whether a frcmod term (e.g. 'ca-ca-cf-ne') occurs in a prmtop term set."""
    t = tuple(term.split('-'))
    if section == 'IMPROPER':     # atom order of impropers differs between frcmod and prmtop
        return any(s == 'IMPROPER' and sorted(q) == sorted(t) for s, q in terms)
    kind = {'BOND': 'BOND', 'ANGLE': 'ANGLE', 'ANGL': 'ANGLE'}.get(section, 'DIHE')
    return (kind, t) in terms or (kind, t[::-1]) in terms


BOND_LENGTH_WARNING_A = 0.03


def bond_length_check(prmtop, cell, classes, limit=BOND_LENGTH_WARNING_A):
    """GAFF2 equilibrium lengths against the reference geometry, per (class, type)
    pair. Returns (rows, warnings); rows hold n, mean reference length, r0, k."""
    top = read_prmtop(prmtop)
    if len(top['types']) != cell.n:
        raise ValueError(f'{prmtop}: {len(top["types"])} atoms, the cell has {cell.n}')
    box = np.diag(cell.M)
    groups = {}
    for i, j, t in top['bonds']:
        d = cell.xyz[j] - cell.xyz[i]
        d -= box * np.round(d / box)
        key = _pair(classes[i], top['types'][i], classes[j], top['types'][j])
        groups.setdefault(key, []).append((float(np.linalg.norm(d)), top['r0'][t], top['k'][t]))
    rows, warnings = [], []
    for key, v in sorted(groups.items(), key=str):
        v = np.array(v)
        (c1, t1), (c2, t2) = key
        row = dict(bond=f'{t1}-{t2}', classes=[c1, c2], n=len(v), reference_A=float(v[:, 0].mean()),
                   r0_A=float(v[:, 1].mean()), k=float(v[:, 2].mean()))
        row['r0_minus_reference_A'] = row['r0_A'] - row['reference_A']
        rows.append(row)
        if abs(row['r0_minus_reference_A']) > limit:
            warnings.append(f'{row["bond"]} (classes {c1}-{c2}, {row["n"]} bonds): GAFF2 r0 {row["r0_A"]:.3f} A, '
                            f'reference {row["reference_A"]:.3f} A ({row["r0_minus_reference_A"]:+.3f})')
    return rows, warnings


FRCMOD_SECTIONS = ('MASS', 'BOND', 'ANGLE', 'ANGL', 'DIHE', 'IMPROPER', 'NONBON')


def _dihe_key(line):
    return tuple(x.strip() for x in line[:11].split('-'))


# COF parameter sets (dynemol_agent/data/cof/*.frcmod): torsions fitted to reference data for
# framework linkages that GAFF2/parmchk2 describe badly. Each set is a frcmod file with a DIHE
# section only; type patterns may use X for any type at any position, and consecutive lines with
# the same pattern are the Fourier terms of one torsion (negative periodicity: more follow).
COF_PARAMETERS = Path(__file__).resolve().parent / 'data' / 'cof'


def read_parameter_set(path):
    """A COF parameter set: dict(name, remark, torsions={pattern 4-tuple: (Fourier terms
    (idivf, pk, phase, |pn|), ...)}). Only DIHE entries are supported."""
    path = Path(path)
    lines = path.read_text().splitlines()
    torsions, section, last = {}, None, None
    for n, line in enumerate(lines[1:], 2):
        head = line.strip().upper()
        if head in FRCMOD_SECTIONS:
            section = head
            continue
        if not line.strip():
            continue
        if section != 'DIHE':
            raise ValueError(f'{path.name}:{n}: only DIHE entries are supported in COF parameter sets')
        key = _dihe_key(line)
        f = line[11:].split()
        idivf, pk, phase, pn = int(f[0]), float(f[1]), float(f[2]), float(f[3])
        if len(key) != 4:
            raise ValueError(f'{path.name}:{n}: not a torsion entry')
        if last is not None and last[0] == key and last[1] < 0:
            torsions[key] = torsions[key] + ((idivf, pk, phase, abs(pn)),)
        elif key in torsions:
            raise ValueError(f'{path.name}:{n}: {"-".join(key)} given twice')
        else:
            torsions[key] = ((idivf, pk, phase, abs(pn)),)
        last = (key, pn)
    if last is not None and last[1] < 0:
        raise ValueError(f'{path.name}: the last term of {"-".join(last[0])} has a negative periodicity')
    return dict(name=path.stem, remark=lines[0].strip() if lines else '', torsions=torsions)


def cof_parameter_sets(directory=COF_PARAMETERS):
    """Every parameter set in `directory`, by name."""
    return [read_parameter_set(f) for f in sorted(Path(directory).glob('*.frcmod'))]


def _pattern_matches(pattern, torsion):
    return any(all(p in ('X', t) for p, t in zip(pattern, tt)) for tt in (torsion, torsion[::-1]))


def match_cof_parameters(torsions, sets):
    """{torsion: (Fourier terms, 'set pattern')} for the torsions (type 4-tuples) that a set
    entry matches. A torsion matched by two entries is an error: the sets must not overlap."""
    out = {}
    for t in torsions:
        hits = [(fourier, f'{s["name"]} {"-".join(pat)}') for s in sets
                for pat, fourier in s['torsions'].items() if _pattern_matches(pat, t)]
        if len(hits) > 1:
            raise ValueError(f'torsion {"-".join(t)} is matched by more than one COF parameter entry: '
                             + ', '.join(src for _, src in hits))
        if hits:
            out[t] = hits[0]
    return out


def replace_torsions(text, terms):
    """frcmod text with the DIHE entries of `terms` ({type 4-tuple: (Fourier terms, source)})
    replaced, or added where parmchk2 wrote none (the torsion then came from a gaff2.dat
    wildcard, which a specific entry overrides). Other lines are kept as they are."""
    keys = set(terms) | {t[::-1] for t in terms}
    rows = []
    for t, (fourier, source) in sorted(terms.items()):
        name = '-'.join(f'{x:<2s}' for x in t)
        for n, (idivf, pk, phase, pn) in enumerate(fourier):
            pn = -abs(pn) if n < len(fourier) - 1 else abs(pn)   # negative: more terms follow
            rows.append(f'{name}{idivf:4d}{pk:9.3f}{phase:14.3f}{pn:16.3f}      '    # parmchk2's layout
                        f'{source} (dynemol-agent COF parameters)')
    out, section, done = [], None, False
    for line in text.splitlines():
        head = line.strip().upper()
        if head in FRCMOD_SECTIONS:
            if section == 'DIHE' and not done:
                out.extend(rows)
                done = True
            if head == 'IMPROPER' and not done:          # no DIHE section: add one
                out.extend(['DIHE', *rows, ''])
                done = True
            section = head
            out.append(line)
            continue
        if section == 'DIHE' and line.strip() and _dihe_key(line) in keys:
            continue
        if section == 'DIHE' and not line.strip() and not done:
            out.extend(rows)
            done = True
        out.append(line)
    if not done:
        out.extend(['DIHE', *rows, ''])
    return '\n'.join(out) + '\n'


PENALTY_REPORT = 100.


def frcmod_penalties(text, threshold=PENALTY_REPORT):
    """Terms parmchk2 estimated with a penalty score above threshold, worst first."""
    section, out = None, []
    for line in text.splitlines():
        head = line.strip().upper()
        if head in ('MASS', 'BOND', 'ANGLE', 'ANGL', 'DIHE', 'IMPROPER', 'NONBON'):
            section = head
            continue
        m = re.search(r'penalty score\s*=\s*([\d.]+)', line, re.I)
        if m and float(m.group(1)) > threshold:
            term = re.split(r'\s{2,}|\s+\d', line.strip(), maxsplit=1)[0].replace(' ', '')
            src = re.search(r'(same as|using)\s+(.*?)\s*,?\s*penalty', line, re.I)
            out.append(dict(section=section, term=term, penalty=float(m.group(1)),
                            source=src.group(2).strip() if src else ''))
    best = {}
    for row in out:              # a torsion with several Fourier terms is listed once
        key = (row['section'], row['term'])
        if key not in best or row['penalty'] > best[key]['penalty']:
            best[key] = row
    return sorted(best.values(), key=lambda r: -r['penalty'])
