"""Periodic covalent frameworks (2D COF layers): cell, fragment and charge transfer.

Antechamber cannot type or charge an infinite structure, so the route is:

  1. read the cell (PDB with CRYST1, CIF, or XYZ plus a cell), convert a
     hexagonal cell to its orthorhombic supercell (a, a+2b: twice the atoms),
     replicate in plane and set the c spacer;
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
from math import radians, cos, sin, sqrt, degrees, acos
import re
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
CAP_SHELL = 3          # atoms within this many bonds of a cap give no charge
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
                                 stage='framework', fix='write the element symbols into columns 77-78.')
            el.append(e)
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if M is None:
        raise AgentError(f'{path}: no CRYST1 record, so the periodic cell is unknown.',
                         stage='framework', fix='add a CRYST1 record or give the cell with --cell.')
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
    p = [_cif_number(tags[f'_cell_{k}']) for k in
         ('length_a', 'length_b', 'length_c', 'angle_alpha', 'angle_beta', 'angle_gamma')]
    M = cell_from_parameters(*p)
    ops, sites = [], None
    for head, rows in loops:
        key = next((h for h in head if h in ('_symmetry_equiv_pos_as_xyz', '_space_group_symop_operation_xyz')), None)
        if key:
            ops = [_symop(r[head.index(key)]) for r in rows]
        if '_atom_site_fract_x' in head:
            sites = (head, rows)
    if sites is None:
        raise AgentError(f'{path}: no _atom_site_fract_x loop.', stage='framework')
    head, rows = sites
    col = {h: head.index(h) for h in head}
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


def read_cp2k_cell(path):
    """&CELL of a CP2K input: A/B/C vectors or ABC [+ ALPHA_BETA_GAMMA]."""
    vec, abc, ang = {}, None, (90., 90., 90.)
    inside = False
    for line in open(path):
        w = line.split('!')[0].split('#')[0].split()
        if not w:
            continue
        k = w[0].upper()
        if k == '&CELL':
            inside = True
        elif k == '&END' and inside and (len(w) == 1 or w[1].upper() == 'CELL'):
            break
        elif inside and k in ('A', 'B', 'C') and len(w) >= 4:
            vec[k] = [float(x) for x in w[1:4]]
        elif inside and k == 'ABC':
            abc = [float(x) for x in w[-3:]]
        elif inside and k == 'ALPHA_BETA_GAMMA':
            ang = [float(x) for x in w[-3:]]
    if len(vec) == 3:
        return np.array([vec['A'], vec['B'], vec['C']])
    if abc:
        return cell_from_parameters(*abc, *ang)
    raise AgentError(f'{path}: no &CELL vectors or ABC found.', stage='framework')


def read_xyz(path, cell):
    lines = open(path).read().splitlines()
    n = int(lines[0].split()[0])
    rec = [l.split() for l in lines[2:2 + n]]
    if cell is None:
        m = re.search(r'Lattice="([^"]+)"', lines[1])
        if not m:
            raise AgentError(f'{path}: an XYZ file has no cell.', stage='framework',
                             fix='give --cell (a b c [alpha beta gamma], or a CP2K input with &CELL), '
                                 'or use extended XYZ with Lattice="...".')
        cell = np.array([float(x) for x in m.group(1).split()]).reshape(3, 3)
    return Cell([r[0] for r in rec], [[float(x) for x in r[1:4]] for r in rec], cell)


def read_cell(path, cell=None):
    """cell: None, a CP2K input path, or 3/6 numbers (a b c [alpha beta gamma])."""
    path = str(path)
    if isinstance(cell, str):
        cell = read_cp2k_cell(cell)
    elif cell is not None and np.asarray(cell).shape != (3, 3):
        cell = cell_from_parameters(*cell)
    low = path.lower()
    if low.endswith('.pdb'):
        c = read_pdb(path)
        return Cell(c.el, c.xyz, cell) if cell is not None else c
    if low.endswith('.cif'):
        return read_cif(path)
    if low.endswith('.xyz'):
        return read_xyz(path, cell)
    raise AgentError(f'{path}: unknown structure format (use .pdb, .cif or .xyz).', stage='framework')


# --------------------------------------------------------------- cell shape
def to_layer_orthorhombic(cell, *, spacer=None, angle_tol=1.0, length_tol=0.01, strain_tol=0.05):
    """Orthorhombic cell for a layer in the ab plane, with c along z.

    gamma ~ 90: kept (a and b rotated onto x and y).
    gamma ~ 120 or 60 with |a| ~ |b|: a' = a, b' = a + 2b (or 2b - a);
    twice the atoms. The small residual skew of a nearly hexagonal cell is
    removed by an affine map, and its size is reported.
    spacer: new c (angstrom); the layer is centred at c/2.
    Returns (new Cell, notes).
    """
    (la, lb, lc), (al, be, ga) = cell.lengths_angles()
    notes = []
    if abs(al - 90) > angle_tol or abs(be - 90) > angle_tol:
        raise AgentError(f'alpha = {al:.2f}, beta = {be:.2f}: c is not normal to the layer.',
                         stage='framework', fix='give a cell with c perpendicular to ab.')
    fr = cell.frac()
    a, b, c = cell.M
    if abs(ga - 90) <= angle_tol:
        new, images = np.array([a, b, c]), [(0, 0)]
    elif abs(lb - la) / la <= length_tol and (abs(ga - 120) <= angle_tol or abs(ga - 60) <= angle_tol):
        if abs(ga - 120) <= angle_tol:
            new, images = np.array([a, a + 2 * b, c]), [(0, 0), (0, 1)]
        else:
            new, images = np.array([a, 2 * b - a, c]), [(0, 0), (0, 1)]
        notes.append(f'hexagonal cell (gamma {ga:.3f}) -> orthorhombic, {len(images)}x atoms')
    else:
        raise AgentError(f'In-plane cell |a| = {la:.3f}, |b| = {lb:.3f}, gamma = {ga:.3f}: '
                         'neither rectangular nor hexagonal.', stage='framework',
                         fix='supply a rectangular or hexagonal cell.')
    xyz = np.vstack([(fr + [i, j, 0]) @ cell.M for i, j in images])
    el = cell.el * len(images)
    f = xyz @ np.linalg.inv(new)
    f[:, :2] %= 1.0
    # target orthorhombic box: lengths along the new a, its in-plane normal, and z
    ex = new[0] / np.linalg.norm(new[0])
    ez = np.array([0., 0., 1.])
    ey = np.cross(ez, ex)
    Lx, Ly = float(new[0] @ ex), float(new[1] @ ey)
    skew = float(new[1] @ ex)
    if abs(skew) > strain_tol * Ly:
        raise AgentError('Orthorhombic conversion would strain the cell too much.', stage='framework')
    if abs(skew) > 1e-6:
        notes.append(f'residual in-plane skew {skew:+.4f} A over b = {Ly:.3f} A '
                     f'({degrees(np.arctan2(abs(skew), Ly)):.3f} deg) removed')
    Lz = float(new[2] @ ez)
    z = xyz[:, 2].copy()
    if spacer is not None:
        span = z.max() - z.min()
        if spacer < span + 10:
            raise AgentError(f'spacer {spacer} A leaves less than 10 A of vacuum '
                             f'(layer thickness {span:.2f} A).', stage='framework')
        z += spacer / 2 - (z.max() + z.min()) / 2
        Lz = float(spacer)
        notes.append(f'c set to {Lz:.2f} A, layer centred at z = {Lz/2:.2f} A')
    box = np.diag([Lx, Ly, Lz])
    out = np.column_stack([f[:, 0] * Lx, f[:, 1] * Ly, z])
    return Cell(el, out, box), notes


def replicate(cell, nx, ny, nz=1):
    if not cell.is_orthorhombic():
        raise ValueError('replicate() expects an orthorhombic cell')
    shifts = [np.array([i, j, k]) @ cell.M for k in range(nz) for j in range(ny) for i in range(nx)]
    xyz = np.vstack([cell.xyz + s for s in shifts])
    return Cell(cell.el * len(shifts), xyz, cell.M * np.array([nx, ny, nz])[:, None])


def replication_for_cutoff(cell, cutoff, periodic=(1, 1, 0)):
    """Smallest (nx, ny, nz) so that every periodic side exceeds 2 * cutoff."""
    L = np.diag(cell.M)
    return tuple(int(np.ceil(2 * cutoff / L[k] + 1e-9)) if periodic[k] else 1 for k in range(3))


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
        raise AgentError('Unusual coordination in the periodic bond graph.', stage='framework',
                         details=bad[:10], fix='check the cell vectors and the coordinates.')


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
    ring system (aryl-imine, aryl-aryl, aryl-amine ... links). Returns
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
    cut = set()
    for i in range(cell.n):
        for j, s in nb[i]:
            if cell.el[i] == 'H' or cell.el[j] == 'H':
                continue
            if (i, j, s) in ring or (j, i, tuple(-x for x in s)) in ring:
                continue
            if (system[i] is not None or system[j] is not None) and system[i] != system[j]:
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
def transfer(cell, nb, classes, frag, fragment_mol2, *, cap_shell=CAP_SHELL):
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
    types = [ctype[c] for c in classes]
    q = np.array([cq[c] for c in classes])
    resid = float(q.sum())
    q -= resid / len(q)
    q = np.round(q, 6)
    q[np.argmax(np.abs(q))] -= round(float(q.sum()), 6)
    lines.insert(0, f'charge residual before neutralizing: {resid:+.4f} e over {len(q)} atoms '
                    f'({resid/len(q):+.5f} e per atom)')
    return types, q, lines


def periodic_bonds(nb):
    return sorted({tuple(sorted((i, j))) for i in range(len(nb)) for j, _ in nb[i]})


def leap_input(mol2, frcmod, box, prmtop='cof.prmtop', inpcrd='cof.inpcrd', resname='COF'):
    return (f'source leaprc.gaff2\nloadamberparams {frcmod}\n{resname} = loadmol2 {mol2}\n'
            f'set {resname} box {{ {box[0]:.4f} {box[1]:.4f} {box[2]:.4f} }}\n'
            f'saveamberparm {resname} {prmtop} {inpcrd}\nquit\n')
