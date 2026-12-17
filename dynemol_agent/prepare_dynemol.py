"""Mode 2 preparation: user-supplied structures with a Dynemol-ready force field.

Inputs
    forcefield directory   input.prm and one RES.psf per species (Dynemol GAFF/NAMD format)
    components             (RES, single-molecule PDB or None, count); the PDB atom types
                           (columns 13-16) must equal the PSF atom types, in order. Without
                           a PDB the molecule is built from its PSF (dynemol_agent.psf_geometry).
    center                 optional residue (count 1) fixed at the box centre, e.g. a solute

No parameter is generated or changed. The agent checks that the inputs agree with each
other (atom types, masses, charges, parameter coverage), packs the box with Packmol,
writes card.inpt and input.pdb, and records everything in preparation.json, with the same
layout as Mode 1 so relax, relax-internal-T and thermalize run unchanged.
"""
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .errors import AgentError

NA = 6.02214076e23
# Standard atomic weights (IUPAC, abridged), elements 1-86.
_SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn '
            'Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce '
            'Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn').split()
_WEIGHTS = (1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990,
            24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.95, 39.098, 40.078, 44.956, 47.867,
            50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922,
            78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 97., 101.07,
            102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29,
            132.91, 137.33, 138.91, 140.12, 140.91, 144.24, 145., 150.36, 151.96, 157.25, 158.93,
            162.50, 164.93, 167.26, 168.93, 173.05, 174.97, 178.49, 180.95, 183.84, 186.21,
            190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98, 209., 210., 222.)
STANDARD_MASS = {s.upper(): w for s, w in zip(_SYMBOLS, _WEIGHTS)}
MASS_TOLERANCE = 0.1   # g/mol; larger differences mean the agent's kinetic temperatures,
                       # computed with PSF masses, would not be Dynemol's (which uses elements)
STAGE = 'prepare_dynemol'
DWFF_TYPES = ('DIFFUSE', 'SPC_LIKE', 'QMMM')     # Dynemol use_DWFF_type
DWFF_RESIDUE = 'HOH'                             # Dynemol switches DWFF on for this residue
DWFF_PAIRS = {('HX', 'OX'), ('OX', 'OX'), ('HX', 'HX')}


# ---------------------------------------------------------------- readers

def read_psf(path):
    """Atoms (name, type, charge, mass, residue) and bonded index lists of a PSF."""
    lines = Path(path).read_text().splitlines()
    out = dict(atoms=[], bonds=[], angles=[], dihedrals=[], impropers=[])
    sections = {'!NATOM': None, '!NBOND': ('bonds', 2), '!NTHETA': ('angles', 3),
                '!NPHI': ('dihedrals', 4), '!NIMPHI': ('impropers', 4)}
    i = 0
    while i < len(lines):
        fields = lines[i].split()
        tag = next((t for t in sections if len(fields) > 1 and fields[1].startswith(t)), None)
        if tag is None:
            i += 1
            continue
        n = int(fields[0])
        if tag == '!NATOM':
            for row in lines[i+1:i+1+n]:
                f = row.split()
                if len(f) < 8:
                    raise AgentError(f'Short PSF atom record: {row!r}', stage=STAGE, where=path)
                out['atoms'].append(dict(residue=f[3], name=f[4], type=f[5].upper(),
                                         charge=float(f[6]), mass=float(f[7])))
            i += 1 + n
            continue
        key, width = sections[tag]
        numbers = []
        i += 1
        while len(numbers) < n*width and i < len(lines):
            numbers += [int(x) for x in lines[i].split()]
            i += 1
        if len(numbers) != n*width:
            raise AgentError(f'PSF section {tag} declares {n} entries but lists {len(numbers)//width}.',
                             stage=STAGE, where=path)
        out[key] = [tuple(numbers[j:j+width]) for j in range(0, len(numbers), width)]
    if not out['atoms']:
        raise AgentError('PSF has no !NATOM section.', stage=STAGE, where=path)
    return out


def _numbers(tokens):
    out = []
    for t in tokens:
        try:
            out.append(float(t))
        except ValueError:
            pass
    return tuple(out)


def read_prm(path):
    """Masses, LJ types and bonded type entries of a Dynemol input.prm.

    Also records entries defined more than once (`duplicates`: key -> [(line, values)]) for
    masses, nonbonded types, bonds, angles and special pairs. Dihedrals and impropers may
    legitimately repeat (several Fourier terms) and are not compared.
    """
    names = {'ATOMS', 'BONDS', 'ANGLES', 'DIHEDRALS', 'IMPROPERS', 'NONBONDED', 'SPECIALPAIRS'}
    prm = dict(mass={}, lj=set(), bonds=set(), angles=set(), dihedrals=set(), impropers=set(),
               special={})
    seen = {}
    def remember(kind, key, number, values):
        seen.setdefault((kind, key), []).append((number, values))
    section = None
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.split('!', 1)[0].strip()
        if not line:
            continue
        if line in names or line.split()[0] in names and len(line.split()) == 1:
            section = line
            continue
        f = line.split()
        if section == 'ATOMS' and f[0] == 'MASS' and len(f) >= 4:
            remember('MASS', f[2].upper(), number, _numbers(f[3:4]))
        elif section == 'NONBONDED' and len(f) >= 4 and f[1] in ('LJ', 'BUCK'):
            remember('NONBONDED', f[0].upper(), number, (f[1],) + _numbers(f[2:]))
        elif section == 'BONDS' and len(f) >= 4:
            key = tuple(t.upper() for t in f[:2])
            remember('BONDS', min(key, key[::-1]), number, _numbers(f[2:]))
        elif section == 'ANGLES' and len(f) >= 5:
            key = tuple(t.upper() for t in f[:3])
            remember('ANGLES', min(key, key[::-1]), number, _numbers(f[3:]))
        elif section == 'SPECIALPAIRS' and len(f) >= 3:
            remember('SPECIALPAIRS', tuple(sorted(t.upper() for t in f[:2])), number,
                     (f[2].upper(),) + _numbers(f[3:]))
        if section == 'ATOMS' and f[0] == 'MASS' and len(f) >= 4:
            prm['mass'][f[2].upper()] = float(f[3])
        elif section == 'NONBONDED' and len(f) >= 4 and f[1] in ('LJ', 'BUCK'):
            prm['lj'].add(f[0].upper())
        elif section == 'BONDS' and len(f) >= 4:
            prm['bonds'].add(tuple(t.upper() for t in f[:2]))
        elif section == 'ANGLES' and len(f) >= 5:
            prm['angles'].add(tuple(t.upper() for t in f[:3]))
        elif section == 'DIHEDRALS' and len(f) >= 7:
            prm['dihedrals'].add(tuple(t.upper() for t in f[:4]))
        elif section == 'IMPROPERS' and len(f) >= 6:
            prm['impropers'].add(tuple(t.upper() for t in f[:4]))
        elif section == 'SPECIALPAIRS' and len(f) >= 3 and f[2].upper() in ('LJ', 'BUCK', 'DWFF'):
            prm['special'][tuple(sorted(t.upper() for t in f[:2]))] = f[2].upper()
    prm['duplicates'] = {k: v for k, v in seen.items() if len(v) > 1}
    return prm


def check_prm_duplicates(prm, path):
    """Stop on an entry defined twice with different values; note harmless repeats."""
    conflicts, repeats = [], []
    for (kind, key), entries in sorted(prm.get('duplicates', {}).items()):
        name = '-'.join(key) if isinstance(key, tuple) else key
        values = {v for _, v in entries}
        where = ', '.join(f'line {n}' for n, _ in entries)
        if len(values) > 1:
            conflicts.append(f'{kind} {name}: ' + '; '.join(
                f'line {n}: {" ".join(str(x) for x in v)}' for n, v in entries))
        else:
            repeats.append(f'{kind} {name} ({where})')
    if conflicts:
        raise AgentError(f'input.prm defines {len(conflicts)} entr{"y" if len(conflicts) == 1 else "ies"} '
                         'more than once with different values; Dynemol would silently use one of them '
                         'for every molecule with that type.', stage=STAGE, where=path, details=conflicts[:8]
                         + (['...'] if len(conflicts) > 8 else []),
                         fix='give each parameter set its own atom type (rename the type in that '
                             "species' PSF, its PDB and its input.prm entries), or delete the unwanted entry.")
    if repeats:
        print(f'NOTE: input.prm repeats {len(repeats)} identical entr{"y" if len(repeats) == 1 else "ies"}: '
              + ', '.join(repeats[:5]) + (' ...' if len(repeats) > 5 else ''), flush=True)


def _matches(entry, types):
    return all(e == 'X' or e == t for e, t in zip(entry, types))


def _covered(kind, entries, types):
    if kind == 'bonds':
        return types in entries or types[::-1] in entries
    if kind == 'angles':
        return types in entries or types[::-1] in entries
    if kind == 'dihedrals':
        return any(_matches(e, types) or _matches(e, types[::-1]) for e in entries)
    # Impropers: the reader also accepts the first two atoms swapped (file order).
    swapped = (types[1], types[0], types[2], types[3])
    return any(_matches(e, types) or _matches(e, swapped) for e in entries)


# ---------------------------------------------------------------- checks

def check_dwff_species(residue, psf, prm, root):
    """Dissociative water (Dynemol DWFF): one OX and two HX, no bonded terms, three DWFF pairs.

    Dynemol replaces the PSF charges of OX/HX by the model's charges (neutral molecule),
    evaluates every OX/HX pair (intramolecular included) with the DWFF two-body term and
    the H-O-H angle with its three-body term; harmonic bonds or angles would count twice.
    """
    types = sorted(a['type'] for a in psf['atoms'])
    where = root/f'{residue}.psf'
    if types != ['HX', 'HX', 'OX']:
        raise AgentError(f'{residue}: a DWFF water must have atom types OX, HX, HX (found {types}).',
                         stage=STAGE, where=where)
    bonded = [f'{k}: {len(psf[k])}' for k in ('bonds', 'angles', 'dihedrals', 'impropers') if psf[k]]
    if bonded:
        raise AgentError(f'{residue}: a DWFF water must have no bonded terms in its PSF.', stage=STAGE,
                         where=where, details=bonded,
                         fix='DWFF supplies the O-H and H-O-H interactions; set !NBOND, !NTHETA, '
                             '!NPHI and !NIMPHI to 0.')
    missing = sorted('-'.join(p) for p in DWFF_PAIRS if prm['special'].get(p) != 'DWFF')
    if missing:
        raise AgentError(f'{residue}: input.prm does not declare the DWFF special pairs {missing}.',
                         stage=STAGE, where=root/'input.prm',
                         fix='add "OX HX DWFF", "OX OX DWFF" and "HX HX DWFF" to SPECIALPAIRS.')


def check_species(residue, pdb, psf, prm, root, dwff=False):
    """Consistency of one species; returns (normalized template lines, mass, charge)."""
    from .liquid_workflow import check_single_molecule_pdb
    lines = check_single_molecule_pdb(
        pdb, fix_missing_elements='write each atom\'s chemical symbol in columns 77-78 '
                                  '(and its atom type in columns 13-16).')
    atoms = psf['atoms']
    where = f'{pdb} and {residue}.psf'
    if len(lines) != len(atoms):
        raise AgentError(f'{residue}: the PDB has {len(lines)} atoms, the PSF {len(atoms)}.',
                         stage=STAGE, where=where)
    if {a['residue'] for a in atoms} != {residue}:
        raise AgentError(f'{residue}.psf names residue(s) {sorted({a["residue"] for a in atoms})}.',
                         stage=STAGE, where=root/f'{residue}.psf')
    bad = [f'atom {i}: PDB type {l[12:16].strip()!r}, PSF type {a["type"]!r}'
           for i, (l, a) in enumerate(zip(lines, atoms), 1) if l[12:16].strip().upper() != a['type']]
    if bad:
        raise AgentError(f'{residue}: PDB atom types (columns 13-16) differ from the PSF types.',
                         stage=STAGE, where=where, details=bad[:5],
                         fix='give the atoms in the PSF order, with the PSF atom types.')
    # The chemical symbol (columns 77-78) must agree with the PSF mass.
    mass_issues, elements = [], []
    for i, (l, a) in enumerate(zip(lines, atoms), 1):
        element = l[76:78].strip().upper()
        ref = STANDARD_MASS.get(element)
        if ref is None:
            mass_issues.append(f'atom {i} ({a["type"]}): unknown chemical symbol {element!r}')
        elif abs(a['mass'] - ref) > MASS_TOLERANCE:
            mass_issues.append(f'atom {i} ({a["type"]}): symbol {element} ({ref}), PSF mass {a["mass"]}')
        elements.append(element)
    if mass_issues:
        raise AgentError(f'{residue}: PDB chemical symbols do not agree with the PSF masses.',
                         stage=STAGE, where=where, details=mass_issues[:5],
                         fix='correct the symbols (columns 77-78) or the PSF masses.')

    # Force-field coverage: every type and every bonded term must have parameters.
    # Dynemol takes masses from the elements, not from input.prm, so a type absent from
    # the ATOMS list is reported but not an error.
    types = [a['type'] for a in atoms]
    absent = sorted({t for t in types if t not in prm['mass']})
    if absent:
        print(f'NOTE: {residue}: atom type(s) {", ".join(absent)} not in the ATOMS (MASS) list of '
              'input.prm; Dynemol uses elemental masses.', flush=True)
    if dwff:
        check_dwff_species(residue, psf, prm, root)
    missing = sorted({f'Lennard-Jones of {t}' for t in types if t not in prm['lj']})
    for kind in ('bonds', 'angles', 'dihedrals', 'impropers'):
        for idx in psf[kind]:
            if not all(1 <= j <= len(atoms) for j in idx):
                raise AgentError(f'{residue}.psf: {kind} entry {idx} refers to a missing atom.',
                                 stage=STAGE, where=root/f'{residue}.psf')
            t = tuple(types[j-1] for j in idx)
            if not _covered(kind, prm[kind], t):
                missing.append(f'{kind[:-1]} {"-".join(t)} (atoms {" ".join(map(str, idx))})')
    if missing:
        raise AgentError(f'{residue}: input.prm has no parameters for {len(missing)} term(s).',
                         stage=STAGE, where=root/'input.prm', details=missing[:8]
                         + (['...'] if len(missing) > 8 else []),
                         fix='add the missing parameters to input.prm; the agent does not generate them.')

    template = []
    for i, (l, a, e) in enumerate(zip(lines, atoms, elements), 1):
        template.append(f'ATOM  {i:5d} {a["type"]:>4s} {residue:3s} A{1:4d}    '
                        f'{l[30:54]}{1.0:6.2f}{0.0:6.2f}          {e:>2s}')
    # DWFF charges replace the PSF charges and sum to zero per molecule.
    charge = 0. if dwff else sum(a['charge'] for a in atoms)
    return template, sum(a['mass'] for a in atoms), charge


def write_card(path, species, temperature, pressure, cutoff, damping, dwff_type=None):
    from .liquid_workflow import card_real
    blocks = ''.join(f'species({i}) % residue = {r}\nspecies({i}) % N_of_molecules = {n}\n'
                     f'species({i}) % N_of_atoms = {a}\nspecies({i}) % flex = true\n'
                     for i, (r, n, a) in enumerate(species, 1))
    Path(path).write_text(f'''DRIVER = MM_Dynamics
file_type = structure
file_format = pdb
t_i = 0.d0
t_f = 0.01
n_t = 1000
PBC = [ 1 , 1 , 1 ]
N_of_species = {len(species)}
N_of_molecules = {sum(n for _, n, _ in species)}
{blocks}thermostat = Berendsen
temperature = {temperature:.12g}
thermal_relaxation_time = 0.00005
pressure = {pressure:.12g}
pressure_relaxation_time = 0.00005
cutoff_radius = {card_real(cutoff)}
damping_Wolf = {card_real(damping)}
driver_MM = MM_Dynamics
read_velocities = false
MM_input_format = GAFF
MM_log_step = 100
MM_frame_step = 1000
''' + (f'use_DWFF_type = {dwff_type}\n' if dwff_type else ''))


def read_structure(path):
    """A complete system PDB: box (CRYST1, right angles) and molecules in file order.

    A molecule is a run of atoms with the same residue name and number. Species are the
    residue names in order of first appearance; the molecules of a species must be
    contiguous (Dynemol's card lists species as consecutive blocks).
    """
    from .liquid_workflow import atom_records
    path = Path(path)
    if not path.is_file():
        raise AgentError('System structure file not found.', stage='input', where=path)
    cryst = [l for l in path.read_text().splitlines() if l.startswith('CRYST1')]
    if not cryst:
        raise AgentError('The system structure has no CRYST1 record (box).', stage='input', where=path,
                         fix='add the periodic box as a CRYST1 record.')
    try:
        box = tuple(float(cryst[0][6+9*i:15+9*i]) for i in range(3))
        angles = tuple(float(cryst[0][33+7*i:40+7*i]) for i in range(3))
    except ValueError:
        raise AgentError('Unreadable CRYST1 record.', stage='input', where=path, details=[cryst[0]])
    if any(not math.isfinite(x) or x <= 0 for x in box) or any(abs(a-90.) > 1e-3 for a in angles):
        raise AgentError('The box must be rectangular with positive lengths.', stage='input', where=path,
                         details=[cryst[0]])
    molecules = []
    for line in atom_records(path):
        key = (line[17:20].strip(), line[22:26].strip())
        if not molecules or molecules[-1][0] != key:
            molecules.append((key, []))
        molecules[-1][1].append(line)
    if not molecules:
        raise AgentError('The system structure has no atoms.', stage='input', where=path)
    order, finished = [], set()
    for (residue, _), _ in molecules:
        if order and residue != order[-1]:
            finished.add(order[-1])
        if residue in finished:
            raise AgentError(f'Residue {residue} appears in more than one block; the molecules of a '
                             'species must be consecutive.', stage='input', where=path)
        if not order or residue != order[-1]:
            order.append(residue)
    return box, [(key[0], lines) for key, lines in molecules], order


def validate_packed(path, templates, tolerance, box, label='Packed structure'):
    """Species order, atom order/types, unique residues, finite coordinates, minimum distance."""
    from .liquid_workflow import atom_records
    from .pdb_utils import check_intermolecular_distances
    atoms = atom_records(path)
    expected = sum(len(t)*n for t, n, _ in templates)
    if len(atoms) != expected:
        raise AgentError(f'{label}: {len(atoms)} atoms; expected {expected}.', stage=STAGE, where=path)
    cursor, seen = 0, set()
    for template, count, residue in templates:
        wanted = [t[12:16].strip() for t in template]
        for _ in range(count):
            group = atoms[cursor:cursor+len(template)]
            ids = {(a[17:20].strip(), int(a[22:26])) for a in group}
            number = next(iter(ids))[1]
            if len(ids) != 1 or next(iter(ids))[0] != residue or number in seen:
                raise AgentError(f'{label}: wrong residue identity or numbering at atom {cursor+1}.',
                                 stage=STAGE, where=path)
            seen.add(number)
            if [a[12:16].strip() for a in group] != wanted:
                raise AgentError(f'{label}: atom types differ from the {residue} template '
                                 f'at atom {cursor+1}.', stage=STAGE, where=path)
            for a in group:
                if not all(math.isfinite(float(a[j:j+8])) for j in (30, 38, 46)):
                    raise AgentError(f'{label} has a nonfinite coordinate.', stage=STAGE, where=path)
            cursor += len(template)
    distances = check_intermolecular_distances(path, box, periodic=True)
    if distances['minimum_distance'] < tolerance - 0.004:
        raise AgentError(f'{label}: minimum intermolecular distance {distances["minimum_distance"]:.3f} A '
                         f'is below the tolerance {tolerance} A.', stage=STAGE, where=path)
    return distances


# ---------------------------------------------------------------- preparation

STRUCTURE_TOLERANCE = 1.0      # A; overlap guard for a supplied system structure


def prepare_dynemol(components, forcefield_dir, output, *, density=None, center=None, temperature=300.,
                    pressure=1., tolerance=2., seed=12345, cutoff=10.0, damping=0.25,
                    dwff_type=None, structure=None):
    """components: [(RES, pdb, count)]; returns the manifest.

    With `structure` (a complete system PDB with CRYST1) no box is packed: the species,
    counts and box come from the file, each species is checked on its first molecule
    and every molecule must repeat its atom types and elements. `components`, if given,
    must agree with the file; `density` is not used.
    """
    from .liquid_workflow import checksum, check_electrostatics
    from .packmol import generate_structure
    from .pdb_utils import convert_to_dynemol
    from .card_validation import validate_card

    ff = Path(forcefield_dir).expanduser().resolve()
    root = Path(output).expanduser().resolve()
    if root.exists():
        raise AgentError('The output directory already exists; preparation never overwrites a run.',
                         stage='input', where=root, fix=f'remove it (rm -rf {root}) or choose another --output.')
    molecules = None
    if structure is not None:
        structure = Path(structure).expanduser().resolve()
        box, molecules, order = read_structure(structure)
        counts = {r: sum(1 for res, _ in molecules if res == r) for r in order}
        found = [(r, counts[r]) for r in order]
        if components and [(r, n) for r, _, n in components] != found:
            raise AgentError('--component does not match the structure file.', stage='input', where=structure,
                             details=[f'structure: {" ".join(f"{r} {n}" for r, n in found)}',
                                      f'given:     {" ".join(f"{r} {n}" for r, _, n in components)}'],
                             fix='leave out --component (the species come from the file) or correct it.')
        components = [(r, None, counts[r]) for r in order]
        density = None
    if not components:
        raise AgentError('No components given.', stage='input',
                         fix='give --component RES [PDB] COUNT.')
    residues = [r for r, _, _ in components]
    if len(set(residues)) != len(residues):
        raise AgentError('A residue is listed twice.', stage='input')
    if dwff_type is not None:
        dwff_type = str(dwff_type).upper().replace('-', '_')
        if dwff_type not in DWFF_TYPES:
            raise AgentError(f'Unknown --dwff-type {dwff_type!r}.', stage='input',
                             fix=f'use one of {", ".join(t.lower() for t in DWFF_TYPES)}.')
        if DWFF_RESIDUE not in residues:
            raise AgentError(f'--dwff-type needs a {DWFF_RESIDUE} component (dissociative water).',
                             stage='input')
    for r, pdb, n in components:
        if r == DWFF_RESIDUE and dwff_type is None:
            raise AgentError(f'Residue {DWFF_RESIDUE} switches on Dynemol\'s dissociative water model.',
                             stage='input', fix='give --dwff-type (diffuse, spc_like or qmmm), or '
                                                'name a non-dissociative water differently (e.g. WAT).')
        if len(r) != 3 or not r.isalnum() or not r.isupper():
            raise AgentError(f'Invalid residue name {r!r}.', stage='input',
                             fix='three uppercase letters or digits.')
        if not 1 <= n <= 9999:
            raise AgentError(f'{r}: count must be between 1 and 9999 (got {n}).', stage='input')
        if pdb is not None and not Path(pdb).is_file():
            raise AgentError(f'{r}: structure file not found.', stage='input', where=pdb)
    if center is not None and structure is not None:
        raise AgentError('--center does not apply to a supplied structure (nothing is packed).', stage='input')
    if center is not None and dict((r, n) for r, _, n in components).get(center) != 1:
        raise AgentError(f'--center {center} must name a component with count 1.', stage='input')
    if sum(n for _, _, n in components) < 2:
        raise AgentError('The system needs at least two molecules.', stage='input')
    for name in ['input.prm'] + [f'{r}.psf' for r in residues]:
        if not (ff/name).is_file():
            raise AgentError(f'{name} is missing from the force-field directory.', stage='input', where=ff,
                             fix='the directory must hold input.prm and one RES.psf per component.')
    if structure is None and (density is None or not (math.isfinite(density) and density > 0)):
        raise AgentError('Give the density (g/cm3) for the box, or a complete --structure.', stage='input')
    if not (math.isfinite(temperature) and temperature > 0
            and math.isfinite(pressure) and math.isfinite(tolerance) and tolerance > 0):
        raise AgentError('Temperature and tolerance must be positive numbers.', stage='input')
    check_electrostatics(cutoff, damping)

    prm = read_prm(ff/'input.prm')
    check_prm_duplicates(prm, ff/'input.prm')
    species, total_mass, total_charge, charges, built = [], 0., 0., {}, {}
    scratch = TemporaryDirectory(prefix='dynemol-agent-')
    for r, pdb, n in components:
        psf = read_psf(ff/f'{r}.psf')
        if molecules is not None:              # first molecule of the species in the structure
            pdb = Path(scratch.name)/f'{r}.pdb'
            pdb.write_text('\n'.join(next(lines for res, lines in molecules if res == r)) + '\nEND\n')
        elif pdb is None:
            from .psf_geometry import build_geometry
            pdb = Path(scratch.name)/f'{r}.pdb'
            built[r] = build_geometry(r, psf, pdb, seed=seed)
            print(f'    {r:<4s} geometry built from {r}.psf: {built[r]["formula"]}, '
                  f'{built[r]["smiles"]}, {built[r]["optimizer"]}', flush=True)
        template, mass, charge = check_species(r, Path(pdb), psf, prm, ff, dwff=(r == DWFF_RESIDUE))
        species.append((r, n, template, mass))
        total_mass += n*mass
        total_charge += n*charge
        charges[r] = charge
    scratch.cleanup()
    if abs(total_charge) > 1e-3:
        raise AgentError(f'The system has net charge {total_charge:+.4f} e; Wolf electrostatics needs a '
                         'neutral system.', stage=STAGE,
                         details=[f'{r}: {q:+.6f} e per molecule' for r, q in charges.items()])
    if molecules is not None:
        templates = {r: tpl for r, _, tpl, _ in species}
        for i, (r, lines) in enumerate(molecules, 1):
            want = [(t[12:16].strip(), t[76:78].strip().upper()) for t in templates[r]]
            got = [(l[12:16].strip(), l[76:78].strip().upper()) for l in lines]
            if got != want:
                raise AgentError(f'Molecule {i} ({r}) differs from the first {r} in atom types or elements.',
                                 stage=STAGE, where=structure,
                                 details=[f'first {r}: {" ".join(t for t, _ in want)}',
                                          f'molecule {i}: {" ".join(t for t, _ in got)}'])
        if not 2*cutoff < min(box) < 100.0:
            raise AgentError(f'The box is {" x ".join(f"{x:.3f}" for x in box)} A; every side must be '
                             f'between {2*cutoff:g} and 100 A (the {cutoff:g} A cutoff must stay below '
                             'half the box).', stage='box', where=structure, fix='use a shorter --cutoff.')
        side = None
    else:
        side = round((total_mass*1e24/(density*NA))**(1/3), 3)
        if not 2*cutoff < side < 100.0:
            raise AgentError(f'The box would be {side:.2f} A; it must be between {2*cutoff:g} and 100 A '
                             f'(the {cutoff:g} A cutoff must stay below half the box).', stage='box',
                             fix='change the number of molecules, or use a shorter --cutoff.')
        box = (side,)*3

    root.mkdir(parents=True)
    (root/'forcefield').mkdir()
    (root/'templates').mkdir()
    ff_files = ['input.prm'] + [f'{r}.psf' for r in residues]
    for name in ff_files:
        shutil.copy2(ff/name, root/'forcefield'/name)
    paths = {}
    for r, n, template, _ in species:
        paths[r] = root/'templates'/f'{r}.pdb'
        paths[r].write_text('\n'.join(template) + '\nEND\n')
    mapping = {t[12:16].strip(): t[76:78].strip() for _, _, tpl, _ in species for t in tpl}
    source_structure = structure
    if source_structure is None:
        packed = generate_structure({paths[r]: n for r, n, _, _ in species}, box, root/'packing',
                                    tolerance=tolerance, seed=seed, periodic=True,
                                    centered=[paths[center]] if center else ())
        structure = convert_to_dynemol(packed, box, mapping, root/'input.pdb')
        distances = validate_packed(structure, [(tpl, n, r) for r, n, tpl, _ in species], tolerance, box)
    else:
        structure = convert_to_dynemol(source_structure, box, mapping, root/'input.pdb')
        distances = validate_packed(structure, [(tpl, n, r) for r, n, tpl, _ in species],
                                    STRUCTURE_TOLERANCE, box, label='Supplied structure')
    card = root/'card.inpt'
    write_card(card, [(r, n, len(tpl)) for r, n, tpl, _ in species], temperature, pressure,
               cutoff, damping, dwff_type)
    result = validate_card(card, structure, system_kind='periodic')
    if not result.ok:
        raise AgentError('Card validation failed.', stage=STAGE, where=card, details=result.errors)
    files = [structure, card] + [root/'forcefield'/n for n in ff_files] + list(paths.values())
    manifest = dict(
        mode='dynemol_forcefield', forcefield_source=str(ff),
        species=[dict(residue=r, count=n, atoms_per_molecule=len(tpl), mass_g_mol=m,
                      net_charge=charges[r],
                      **({'source': built[r]['source'], 'geometry': built[r]} if r in built
                         else {'source': f'first {r} in {source_structure}'} if source_structure
                         else {'source': str(Path(pdb).resolve())}))
                 for (r, n, tpl, m), (_, pdb, _) in zip(species, components)],
        center=center, forcefield_files=ff_files, total_mass_g_mol=total_mass, net_charge=total_charge,
        reference_density_g_cm3=density, box_A=list(box),
        realized_density_g_cm3=total_mass*1e24/(NA*box[0]*box[1]*box[2]),
        structure_source=str(source_structure) if source_structure else None,
        structure_sha256=checksum(source_structure) if source_structure else None,
        temperature_K=temperature, pressure_atm=pressure, cutoff_radius_A=cutoff,
        damping_wolf_per_A=damping, dwff_type=dwff_type,
        packing_tolerance_A=STRUCTURE_TOLERANCE if source_structure else tolerance,
        packing_seed=None if source_structure else seed, distances=distances, card_warnings=list(result.warnings),
        files={str(p.relative_to(root)): checksum(p) for p in files})
    if len(species) == 1:
        manifest.update(residue=species[0][0], count=species[0][1])
    (root/'preparation.json').write_text(json.dumps(manifest, indent=2)+'\n')
    from .report import preparation
    preparation(manifest, root)
    return manifest
