"""`dynemol-agent prepare-framework`: a periodic covalent framework for Dynemol NVT.

The cell in the structure file defines the solid: a layer with a vacuum gap,
a stacked bulk, or a 3D framework. cell -> orthorhombic supercell ->
periodicity per axis -> H-capped fragment -> bond types from connectivity ->
sqm, am1bcc, atomtype (AM1-BCC single points, GAFF2) -> types and charges by symmetry class -> periodic mol2 -> tleap
-> Dynemol force field (export_dynemol) -> relaxation in Dynemol at 0 K and the
fixed cell -> AM1-BCC on the fragment cut from the relaxed framework (repeated
with --recharge N) -> input.pdb and an NVT card.
"""
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np

from . import framework as F
from . import report
from .errors import AgentError
from .liquid_workflow import NA, card_real, check_electrostatics, checksum

# Dynemol's atomic masses (module atomicmass), so that the momentum of the
# Maxwell-Boltzmann velocities is zero with the masses Dynemol uses.
MASS = {'H': 1.00795, 'B': 10.81172, 'C': 12.01078, 'N': 14.00672, 'O': 15.99943,
        'F': 18.9984, 'Si': 28.08553, 'P': 30.97376, 'S': 32.06552, 'Cl': 35.45322,
        'Br': 79.9041}

# sqm keywords for every AM1-BCC run: a single point (maxcyc=0) at the given
# geometry. A free gas-phase optimization of a capped fragment can leave the
# conformation the lattice holds (an azine twisted by 90 degrees in n3-cof);
# the geometry is relaxed in the periodic framework instead (anneal). The
# other two are antechamber's defaults, which -ek replaces.
SQM_KEYWORDS = "qm_theory='AM1', maxcyc=0, scfconv=1.d-10, ndiis_attempts=700,"


def write_framework_card(path, residue, atoms, temperature, cutoff, damping, pbc,
                         dt_fs=0.2, duration_ps=2.0, tau_t_ps=0.1, read_velocities=True):
    steps = int(round(duration_ps * 1000 / dt_fs))
    Path(path).write_text(f'''DRIVER = MM_Dynamics
file_type = structure
file_format = pdb
t_i = 0.d0
t_f = {card_real(duration_ps)}
n_t = {steps}
PBC = [ {pbc[0]} , {pbc[1]} , {pbc[2]} ]
N_of_species = 1
N_of_molecules = 1
species(1) % residue = {residue}
species(1) % N_of_molecules = 1
species(1) % N_of_atoms = {atoms}
species(1) % flex = true
thermostat = Berendsen
temperature = {temperature:.12g}
thermal_relaxation_time = {tau_t_ps:g}
cutoff_radius = {card_real(cutoff)}
damping_Wolf = {card_real(damping)}
driver_MM = MM_Dynamics
read_velocities = {'true' if read_velocities else 'false'}
MM_input_format = GAFF
MM_log_step = 100
MM_frame_step = 1000
''')


def write_dynemol_pdb(path, cell, types, residue):
    L = np.diag(cell.M)
    lines = ['REMARK   Periodic framework prepared for Dynemol',
             f'CRYST1{L[0]:9.3f}{L[1]:9.3f}{L[2]:9.3f}{90:7.2f}{90:7.2f}{90:7.2f} P 1           1']
    for k, (t, e, p) in enumerate(zip(types, cell.el, cell.xyz)):
        lines.append(f'ATOM  {k+1:5d} {t.upper():<4s} {residue:3s}  {1:4d}    '
                     f'{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{1.:6.2f}{0.:6.2f}          {e:>2s}')
    lines.extend(['MASTER', 'END'])          # Dynemol stops reading at MASTER
    Path(path).write_text('\n'.join(lines) + '\n')


def _run(command, workdir, log):
    from .ambertools import run_command
    try:
        run_command(command, workdir, log)
    except RuntimeError as exc:
        raise AgentError(f'{command[0]} failed.', stage='parameterization', where=workdir / log,
                         details=[str(exc)], fix=f'read {workdir / log}.') from None


def coverage_depth(frag, classes):
    """Deepest averaging shell the fragment supports: every class keeps an atom
    more than this many bonds from every cap."""
    deepest = {}
    for o, d in zip(frag['origin'], frag['capdist']):
        if o is not None:
            deepest[classes[o]] = max(deepest.get(classes[o], 0), d)
    return min(deepest[c] for c in set(classes)) - 1


def am1bcc_charges(work, frag):
    """AM1-BCC charges and GAFF2 types of a capped fragment (fragment.mol2 in
    `work`) -> fragment_bcc.mol2. Returns the source of the bond types.

    Bond types: antechamber's own (bondtype, run when it converts the fragment
    to AC) whenever every atom's bond orders add up to its valence, which is
    the usual case; otherwise, from connectivity (framework.bond_codes), with a
    note. antechamber's -c bcc cannot be used for that fallback, since it always
    re-perceives bond orders (it overrides -j 0), and in a large cross-conjugated
    fragment its search can settle on an impossible structure (4pe-1p: a
    quinoid ring with C=N=C, typed n1). So the charges are built in steps with
    the chosen bond types: sqm (AM1 Mulliken charges at the given geometry),
    am1bcc (-j 1: BCC atom types only), atomtype (GAFF2), and charges of
    equivalent atoms averaged, as antechamber does. On n3-cof this reproduces
    antechamber's -c bcc on every atom."""
    _run(['antechamber', '-i', 'fragment.mol2', '-fi', 'mol2', '-o', 'fragment.ac', '-fo', 'ac',
          '-pf', 'y'], work, 'antechamber_ac.log')
    codes = F.read_ac_bonds(work / 'fragment.ac', frag['bonds'])
    bad = F.valence_errors(frag['el'], frag['bonds'], codes)
    source = 'antechamber'
    if bad:
        try:
            codes = F.bond_codes(frag['el'], frag['bonds'])
        except ValueError as exc:
            raise AgentError(f'No valid bond-order structure for the capped fragment: {exc}.',
                             stage='fragment', where=work / 'fragment.mol2',
                             fix='the fragment must be a neutral closed-shell molecule of H, C, N, O, '
                                 'S and halogens; check the structure (missing H, charged groups).') from None
        source = (f'connectivity (antechamber bondtype gave atoms {", ".join(map(str, bad[:6]))} '
                  f'an impossible valence)')
        print(f'    bond types: from connectivity; antechamber gave {len(bad)} atom(s) an impossible '
              f'valence', flush=True)
    F.set_ac_bonds(work / 'fragment.ac', work / 'fragment_bonds.ac', frag['bonds'], codes)
    _run(['antechamber', '-i', 'fragment_bonds.ac', '-fi', 'ac', '-o', 'fragment_mul.ac', '-fo', 'ac',
          '-c', 'mul', '-nc', '0', '-j', '0', '-pf', 'y', '-ek', SQM_KEYWORDS], work, 'antechamber.log')
    F.set_ac_bonds(work / 'fragment_mul.ac', work / 'fragment_pre.ac', frag['bonds'], codes)
    _run(['am1bcc', '-i', 'fragment_pre.ac', '-o', 'fragment_bcc.ac', '-f', 'ac', '-s', '2', '-j', '1'],
         work, 'am1bcc.log')
    _run(['atomtype', '-i', 'fragment_bcc.ac', '-o', 'fragment_typed.ac', '-p', 'gaff2'], work, 'atomtype.log')
    atoms = F.read_ac_atoms(work / 'fragment_typed.ac')
    if len(atoms) != len(frag['el']):
        raise AgentError(f'atomtype returned {len(atoms)} atoms for a fragment of {len(frag["el"])}.',
                         stage='parameterization', where=work / 'fragment_typed.ac')
    charges = F.equalize(frag['el'], frag['bonds'], [q for _, q in atoms])
    F.write_mol2(work / 'fragment_bcc.mol2', 'FRAGMENT', 'FRG', frag['el'], frag['xyz'],
                 [t for t, _ in atoms], charges, frag['bonds'])
    (work / 'bond_types.txt').write_text(source + '\n')
    return source


def fragment_charges(big, nb, classes, amber, *, limit=F.CHARGE_RESIDUAL_LIMIT,
                     max_fragments=F.MAX_FRAGMENTS):
    """Types and charges from fragments, converged on the neutralization residual.

    The class charges are averaged over fragment atoms more than `shell` bonds
    from every cap. The residual (the sum of the class charges over the cell,
    before neutralizing) measures how much the caps still bias them. Starting
    at F.CAP_SHELL, each fragment is tried at every shell it supports (no new
    antechamber run); while the residual exceeds `limit` e per atom, a fragment
    one shell larger is cut and charged. Stops at the first level within the
    limit, after max_fragments fragments, or when a fragment would exceed
    F.MAX_FRAGMENT atoms; then the level with the smallest residual is used and
    a warning is recorded. Each fragment runs in amber/fragment_NN; the chosen
    one is copied to amber/fragment.mol2, fragment_bcc.mol2 and fragment.json.
    Returns (chosen level, all levels).
    """
    levels, stop, shell = [], None, F.CAP_SHELL
    for index in range(1, max_fragments + 1):
        try:
            frag = F.cut_fragment(big, nb, classes, cap_shell=shell)
        except AgentError as exc:
            if not levels:
                raise
            stop = 'no larger fragment: ' + str(exc).splitlines()[0]
            break
        if F.electron_count(frag['el']) % 2:
            raise AgentError('The capped fragment has an odd number of electrons.', stage='fragment',
                             fix='this framework needs a hand-made fragment.')
        work = amber / f'fragment_{index:02d}'
        work.mkdir()
        F.write_mol2(work / 'fragment.mol2', 'FRAGMENT', 'FRG', frag['el'], frag['xyz'], frag['el'],
                     [0.0] * len(frag['el']), frag['bonds'])
        fc = Counter(frag['el'])
        depth = coverage_depth(frag, classes)
        print(f'    fragment {index}: {len(frag["el"])} atoms '
              f'({" ".join(f"{e}{fc[e]}" for e in sorted(fc))}), {frag["caps"]} H caps; '
              'AM1-BCC ...', flush=True)
        bond_source = am1bcc_charges(work, frag)
        for s_ in range(shell, depth + 1):
            types, charges, notes, residual = F.transfer(big, nb, classes, frag, work / 'fragment_bcc.mol2',
                                                         cap_shell=s_, return_residual=True)
            per_atom = residual / big.n
            level = dict(shell=s_, cut_shell=shell, fragment=work.name, fragment_atoms=len(frag['el']),
                         residual_e=residual,
                         residual_e_per_atom=per_atom, converged=abs(per_atom) <= limit)
            level['bond_types'] = bond_source
            levels.append(dict(level, frag=frag, work=work, types=types, charges=charges, notes=notes))
            print(f'    charges, shell > {s_}: residual {per_atom:+.5f} e/atom'
                  + ('  (within the limit)' if level['converged'] else ''), flush=True)
            if level['converged']:
                break
        if levels[-1]['converged']:
            break
        shell = depth + 1                 # the next fragment must support one more shell
    else:
        stop = f'{max_fragments} fragments charged'
    chosen = levels[-1] if levels[-1]['converged'] else min(levels, key=lambda lv: abs(lv['residual_e_per_atom']))
    if not chosen['converged']:
        chosen['notes'] = chosen['notes'] + [
            f'WARNING: charges not converged ({stop}); using {chosen["fragment"]} with shell > {chosen["shell"]}, '
            f'residual {chosen["residual_e_per_atom"]:+.5f} e/atom, above the {limit:g} limit']
    for name in ('fragment.mol2', 'fragment_bcc.mol2'):
        shutil.copy2(chosen['work'] / name, amber / name)
    (amber / 'fragment.json').write_text(json.dumps(
        {'origin': chosen['frag']['origin'], 'capdist': chosen['frag']['capdist'],
         'cap_shell': chosen['shell'], 'cut_shell': chosen['cut_shell'],
         'directory': chosen['work'].name}) + '\n')
    chosen['levels'] = [{k: lv[k] for k in ('shell', 'cut_shell', 'fragment', 'fragment_atoms', 'residual_e',
                                            'residual_e_per_atom', 'converged', 'bond_types')} for lv in levels]
    chosen['limit'] = limit
    return chosen, levels


def write_velocities(path, velocities):
    Path(path).write_text(''.join(f'{v[0]:16.6f}{v[1]:16.6f}{v[2]:16.6f}\n' for v in velocities))


GAFF2_ELEMENTS = ('H', 'C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I')   # GAFF2 types and AM1-BCC corrections
BORON_NOTE = ('NOTE: boron is not supported. GAFF2 has no boron atom type, AM1-BCC has no bond charge '
              'corrections for B-O or B-C, and antechamber cannot assign bond types around boron, so a '
              'boronate-ester or boroxine framework cannot be parameterized with GAFF2/AM1-BCC. It needs '
              'boron parameters from outside GAFF2 (e.g. Chiacchio et al., Molecules 2023, 28, 2866, for '
              'aryl boronates), which the agent cannot use yet.')


def check_elements(el):
    """Stop before any work when the structure has elements outside GAFF2/AM1-BCC."""
    other = sorted(set(el) - set(GAFF2_ELEMENTS))
    if not other:
        return
    count = Counter(el)
    found = ', '.join(f'{e} ({count[e]})' for e in other)
    if other == ['B']:
        raise AgentError(f'The structure contains boron: {found}.', stage='input', fix=BORON_NOTE)
    raise AgentError(f'The structure contains elements outside GAFF2/AM1-BCC: {found}.', stage='input',
                     fix=(BORON_NOTE + ' ' if 'B' in other else '') +
                     f'GAFF2 with AM1-BCC charges covers {", ".join(GAFF2_ELEMENTS)}.')


def prepare_framework(structure, output, *, supercell=None, residue='COF', temperature=300.,
                      cutoff=None, damping=None, seed=None, recharge=1, launcher=None,
                      anneal_settings=None, cof_parameters=True, expand_cell=None):
    """recharge: relax-and-recharge passes (0: charges at the input geometry, no Dynemol run).
    expand_cell: percent by which the a and b cell vectors are scaled, with the atoms (a check for
    layer waves; F.expand_cell).
    cof_parameters: apply the COF parameter sets (dynemol_agent/data/cof) to matching torsions
    (parameterize)."""
    root = Path(output).resolve()
    if root.exists():
        raise AgentError('The output directory already exists; preparation never overwrites a run.',
                         stage='input', where=root,
                         fix=f'remove it (rm -rf {root}) or choose another --output.')
    if not re.fullmatch(r'[A-Z][A-Z0-9]{2}', residue) or residue == 'HOH':
        raise AgentError(f'Invalid residue name {residue!r}.', stage='input',
                         fix='use three uppercase letters or digits, starting with a letter.')
    if not (math.isfinite(temperature) and temperature > 0):
        raise AgentError(f'--temperature must be positive (got {temperature}).', stage='input')
    if not isinstance(recharge, int) or isinstance(recharge, bool) or recharge < 0:
        raise AgentError(f'--recharge must be a nonnegative integer (got {recharge}).', stage='input')
    if expand_cell is not None and not (math.isfinite(expand_cell) and 0 < abs(expand_cell) <= 5):
        raise AgentError(f'--expand-cell takes a percent between -5 and 5, not 0 (got {expand_cell}).',
                         stage='input')
    source = F.read_cell(structure)
    check_elements(source.el)                         # unsupported elements stop before anything else
    if recharge:
        from .dynemol import resolve_launcher
        launcher = resolve_launcher(launcher)          # fail before any work, not after the charges
    for prog in ('antechamber', 'am1bcc', 'atomtype', 'parmchk2', 'tleap'):
        if not shutil.which(prog):
            raise AgentError(f'{prog} (AmberTools) is not on PATH.', stage='input',
                             fix='activate the AmberTools environment; see dynemol-agent check-env.')

    # ---- cell
    ortho, notes = F.to_orthorhombic(F.expand_cell(source, expand_cell) if expand_cell else source)
    if expand_cell:
        notes.insert(0, f'a and b expanded by {expand_cell:g}% with the atoms (--expand-cell): a check for '
                        'layer waves, not the reference cell')
    periodic, notes_p = F.periodicity(ortho, cutoff)
    if supercell and len(supercell) != sum(periodic):
        raise AgentError(f'--supercell takes one number per periodic axis ({sum(periodic)} here: '
                         f'{", ".join(a for a, p in zip("xyz", periodic) if p)}).', stage='input')
    if supercell:
        it = iter(supercell)
        supercell = tuple(next(it) if p else 1 for p in periodic)
    reps, cutoff, damping, notes_e = F.electrostatics_plan(
        ortho, cutoff=cutoff, damping=damping, supercell=supercell, periodic=periodic)
    check_electrostatics(cutoff, damping)
    big, note_c = F.centre_on_node(F.replicate(ortho, *reps), periodic)
    notes.append(note_c)
    side = np.diag(big.M)
    short = [k for k in range(3) if periodic[k] and side[k] <= 2 * cutoff]
    if short:
        raise AgentError(f'Box {side.round(3).tolist()} A: a periodic side is not longer than twice '
                         f'the {cutoff:g} A cutoff.', stage='box',
                         fix='use a larger --supercell or a shorter --cutoff.')
    if big.n > 99999:
        raise AgentError(f'{big.n} atoms overflow the PDB serial field.', stage='box')
    try:
        return _prepare(root, source, big, notes + notes_p, reps, cutoff, damping, notes_e,
                        structure, residue, temperature, periodic, seed, recharge, launcher,
                        anneal_settings or AnnealSettings(), cof_parameters,
                        expand_cell or 0.)
    except AgentError as exc:
        # keep the converted cell for inspection when preparation fails
        root.mkdir(parents=True, exist_ok=True)
        F.write_pdb(root / 'framework_cell.pdb', big, residue)
        exc.details = exc.details + (f'converted cell (before typing): {root / "framework_cell.pdb"}',)
        raise


@dataclass(frozen=True)
class AnnealSettings:
    """Relaxation of the framework at the fixed cell before the final charges:
    Dynemol NVT with a 0 K Berendsen bath (velocity-scaling friction, atomic
    thermostat), in chunks, until
    the potential energy changes by less than tolerance over a chunk, or until the
    local geometry the charges depend on (bond lengths, angles, heavy-atom torsions)
    changes by less than the settled_* limits over a chunk: a large monolayer can
    keep rippling for many chunks, a long-wavelength bend that changes the energy
    a little and the charges not at all (it is left to thermalization). Chunks after
    the first continue exactly from the previous one (binary coordinates and
    velocities), so the cuts only serve the stopping test. The friction is
    1/(2 tau): strong in the first chunk (tau 0.1 ps), weaker afterwards (0.5 ps),
    since overdamped soft modes (a rippling sheet) settle faster with less
    friction while stiff modes drain within about a picosecond either way. Each pass
    starts from the structure displaced at random (Gaussian, displacement_A per
    component, no net shift): damped dynamics from rest cannot leave a symmetric
    saddle (a planar layer stays exactly planar), the displaced start can."""
    dt_fs: float = 0.5
    displacement_A: float = 0.02
    thermostat_ps: float = 0.1                   # chunk 1: drains the displacement and stiff modes
    thermostat_later_ps: float = 0.5             # later chunks: near critical damping of soft collective modes
    chunk_ps: float = 2.0
    max_chunks: int = 10
    tolerance_eV_per_atom: float = 1e-5          # 0.01 meV/atom per chunk
    # or: the local geometry the charges depend on has settled over a chunk
    settled_bond_A: float = 0.002
    settled_angle_deg: float = 0.5
    settled_torsion_deg: float = 4.0             # charges ~ sin^2: 4 deg moves them by ~0.0003 e
    bond_stretch: float = 1.5


RECHARGE_LIMIT_E = 1e-3     # largest charge change that ends --recharge iterations
RECHARGE_SUGGEST_E = 0.02   # a larger change in the last pass suggests another --recharge pass
INPUT_RELAX_NOTE_A = 0.03   # heavy-bond rms change on relaxing above which the input looks unrelaxed


def anneal(work, cell, nb, types, residue, forcefield, launcher, periodic, settings=AnnealSettings(), seed=None):
    """Minimize `cell` in Dynemol (card.inpt and forcefield already in `work`),
    from a randomly displaced start. Returns (relaxed cell, followed from `cell`,
    and the record)."""
    from .analysis import NUCLEAR, read_series
    from .continuation import prepare_continuation
    from .dynemol import prepare_run, run
    from .run_validation import check_run
    s = settings
    pairs = np.array(F.periodic_bonds(nb))
    box = np.diag(cell.M)

    def lengths(xyz):
        d = xyz[pairs[:, 1]] - xyz[pairs[:, 0]]
        return np.linalg.norm(d - box * np.round(d / box), axis=1)
    reference = lengths(cell.xyz)
    kick = np.random.default_rng(seed).normal(scale=s.displacement_A, size=cell.xyz.shape)
    kick -= kick.mean(axis=0)
    current = F.Cell(cell.el, cell.xyz + kick, cell.M)
    chunks, previous_end, converged, stopped_by = [], None, False, None
    steps = round(1000 * s.chunk_ps / s.dt_fs)
    previous = None
    for k in range(1, s.max_chunks + 1):
        path = work / f'chunk_{k:02d}'
        try:
            if previous is None:          # the displaced structure, at rest
                start = work / 'start.pdb'
                write_dynemol_pdb(start, F.fold(current, periodic), types, residue)
                prepare_run(path, start, forcefield, work / 'card.inpt', system_kind='framework')
            else:                         # exact continuation: binary coordinates and velocities
                prep = prepare_continuation(previous, path, [previous / f.name for f in forcefield],
                                            duration_ps=s.chunk_ps, steps=steps, system_kind='framework',
                                            updates={'thermal_relaxation_time': s.thermostat_later_ps})
                if not prep.ok:
                    raise ValueError('; '.join(prep.errors))
        except (OSError, ValueError) as exc:
            raise AgentError('The annealing run could not be prepared.', stage='anneal', where=path,
                             details=[str(exc)]) from None
        previous = path
        run(path, launcher=launcher)
        checked = check_run(path)
        if not checked.ok:
            raise AgentError('The annealing run did not finish or does not validate.', stage='anneal',
                             where=path, details=list(checked.errors)[:5])
        series = read_series(path / 'ancillary.trunk' / 'nuclear_dyn.dat', NUCLEAR, s.dt_fs)
        before = current
        current = F.follow(current, _checkpoint_xyz(path, cell.n))
        stretch = float(np.max(lengths(current.xyz) / reference))
        if stretch > s.bond_stretch:
            raise AgentError(f'Annealing: a bond reached {stretch:.2f} x its input length; '
                             'the framework topology broke.', stage='anneal', where=path,
                             fix='inspect frames.pdb; check the force field and the starting structure.')
        e0, e1 = float(series['potential_eV'][0]), float(series['potential_eV'][-1])
        change = (e1 - (e0 if previous_end is None else previous_end)) / cell.n
        local = F.local_change(before, current, nb)
        chunks.append(dict(chunk=path.name, steps=int(series['step'][-1]),
                           thermostat_ps=s.thermostat_ps if k == 1 else s.thermostat_later_ps, potential_start_eV=e0,
                           potential_end_eV=e1, change_eV_per_atom=change,
                           temperature_end_K=float(series['temperature_K'][-1]), max_bond_stretch=stretch,
                           local_change=local))
        previous_end = e1
        if k > 1 and abs(change) < s.tolerance_eV_per_atom:
            converged, stopped_by = True, 'energy'
            break
        if k > 1 and (local['bond_A'] < s.settled_bond_A and local['angle_deg'] < s.settled_angle_deg
                      and local['torsion_deg'] < s.settled_torsion_deg):
            converged, stopped_by = True, 'local geometry'
            break
    first = chunks[0]['potential_start_eV']
    record = dict(settings=asdict(s), displacement_seed=seed,
                  displacement_rms_A=float(np.sqrt(np.mean(np.sum(kick ** 2, axis=1)))),
                  chunks=chunks, converged=converged, stopped_by=stopped_by,
                  energy_change_eV_per_atom=(chunks[-1]['potential_end_eV'] - first) / cell.n,
                  last_change_eV_per_atom=chunks[-1]['change_eV_per_atom'],
                  temperature_end_K=chunks[-1]['temperature_end_K'])
    return current, record


def _checkpoint_xyz(path, n):
    """Final coordinates (A) at full precision from Dynemol's binary checkpoint."""
    import struct
    from .dynemol import COORDS_OUTPUT, inspect_coordinate_restart
    info = inspect_coordinate_restart(path / COORDS_OUTPUT, expected_atoms=n)
    raw = (path / COORDS_OUTPUT).read_bytes()
    endian = '<' if raw[8:12] == struct.pack('<i', 1) else '>'
    rec = struct.Struct(endian + 'ii3s2s2s3d')
    return np.array([rec.unpack_from(raw, 44 + k * rec.size)[5:] for k in range(info['atoms'])])


def recharge_fragment(work, cell, nb, classes, chosen, types, limit=F.CHARGE_RESIDUAL_LIMIT):
    """AM1-BCC single point on the chosen fragment cut again from `cell` (same
    atoms, caps placed again); types must not change. Returns (charges, notes, record)."""
    frag = F.cut_fragment(cell, nb, classes, cap_shell=chosen['cut_shell'])
    if frag['origin'] != chosen['frag']['origin']:
        raise AgentError('The fragment cut from the relaxed framework differs from the first one.',
                         stage='recharge', where=work)
    work.mkdir()
    F.write_mol2(work / 'fragment.mol2', 'FRAGMENT', 'FRG', frag['el'], frag['xyz'], frag['el'],
                 [0.0] * len(frag['el']), frag['bonds'])
    bond_source = am1bcc_charges(work, frag)
    new_types, charges, notes, residual = F.transfer(cell, nb, classes, frag, work / 'fragment_bcc.mol2',
                                                     cap_shell=chosen['shell'], return_residual=True)
    changed = sorted({(t0, t1) for t0, t1 in zip(types, new_types) if t0 != t1})
    if changed:
        raise AgentError('GAFF2 types changed after relaxing the framework: '
                         + ', '.join(f'{a} -> {b}' for a, b in changed[:5]),
                         stage='recharge', where=work / 'fragment_bcc.mol2',
                         fix='the relaxed geometry changed the bond-order perception; '
                             'inspect it, or prepare with --recharge 0.')
    per_atom = residual / cell.n
    if abs(per_atom) > limit:
        notes = notes + [f'WARNING: residual {per_atom:+.5f} e/atom after relaxing, above the {limit:g} limit']
    return charges, notes, dict(directory=str(work.relative_to(work.parent.parent)), bond_types=bond_source,
                                residual_e=residual,
                                residual_e_per_atom=per_atom)


def parameterize(big, nb, classes, bonds, amber, cof_parameters=True):
    """Fragment charges, GAFF2 types and bonded parameters, with the checks that
    depend on neither geometry nor charges (ATTN terms, bond-type pairs).
    cof_parameters: replace the torsions of fragment.frcmod that a COF parameter set matches
    (F.cof_parameter_sets, F.match_cof_parameters); parmchk2's file is kept as
    fragment_parmchk2.frcmod."""
    chosen, levels = fragment_charges(big, nb, classes, amber)
    _run(['parmchk2', '-i', 'fragment_bcc.mol2', '-f', 'mol2', '-o', 'fragment.frcmod', '-s', '2'],
         amber, 'parmchk2.log')
    frcmod = (amber / 'fragment.frcmod').read_text()
    if 'ATTN' in frcmod.upper():
        raise AgentError('parmchk2 could not find reliable parameters for some terms (marked ATTN).',
                         stage='parameterization', where=amber / 'fragment.frcmod',
                         details=[l.strip() for l in frcmod.splitlines() if 'ATTN' in l.upper()][:5])
    fragment_types = [t for _, t, _ in F.read_mol2_atoms(amber / 'fragment_bcc.mol2')]
    fragment_bonds = [tuple(b) for b in chosen['frag']['bonds']]
    substituted, sets, param_notes = [], [], []
    if cof_parameters:
        torsions = (F.bonded_terms(len(fragment_types), fragment_bonds, fragment_types)['torsion']
                    | F.bonded_terms(big.n, bonds, chosen['types'])['torsion'])
        try:
            sets = F.cof_parameter_sets()
            terms = F.match_cof_parameters(torsions, sets)
        except ValueError as exc:
            raise AgentError(f'The COF parameter sets cannot be applied: {exc}', stage='parameterization',
                             where=F.COF_PARAMETERS) from None
        if terms:
            shutil.copy(amber / 'fragment.frcmod', amber / 'fragment_parmchk2.frcmod')
            frcmod = F.replace_torsions(frcmod, terms)
            (amber / 'fragment.frcmod').write_text(frcmod)
            substituted = [dict(torsion='-'.join(t), source=src, terms=[list(f) for f in fourier])
                           for t, (fourier, src) in sorted(terms.items())]
            used = sorted({src.split()[0] for _, src in terms.values()})
            param_notes.append(f'NOTE: {len(terms)} torsion type(s) from COF parameter set(s) '
                                   f'{", ".join(used)} (dynemol_agent/data/cof); parmchk2\'s file kept as '
                                   'fragment_parmchk2.frcmod')
    mismatches = F.type_pair_check(classes, chosen['types'], bonds, chosen['frag'], amber / 'fragment_bcc.mol2',
                                   cap_shell=chosen['shell'])
    if mismatches:
        raise AgentError('Bond types in the cell do not match the fragment: no choice of the types antechamber '
                         'gave each class reproduces the fragment on every bond, so some bonds would get '
                         'parameters of the wrong bond order (GAFF2 ce/cf, cc/cd, ne/nf, nc/nd).',
                         stage='parameterization', where=amber / 'fragment_bcc.mol2', details=mismatches[:5],
                         fix='check the bond types in fragment_bcc.mol2; a larger fragment (a bigger supercell '
                             'or cut shell) may show the missing pairs.')
    breaks = F.paired_type_breaks(chosen['types'], bonds)
    if breaks:
        param_notes.append(f'NOTE: GAFF2 paired types give {len(breaks)} atom(s) two double bonds (e.g. atom '
                               f'{breaks[0][0] + 1} {breaks[0][1]}): the pattern cannot alternate there (as round a '
                               'porphyrin ring), so torsions about those bonds may take terms of the wrong bond order '
                               'unless a COF parameter set covers them')
    uncovered = F.term_coverage(bonds, chosen['types'], fragment_bonds, fragment_types)
    if uncovered:       # only when the types could not be copied per atom (transfer's fallback)
        param_notes.append(f'NOTE: {len(uncovered)} bonded term(s) of the cell have type combinations '
                               'the fragment does not contain (e.g. ' + uncovered[0].split(' is ')[0] + '); '
                               'their parameters come from GAFF2 alone')
    return dict(chosen=chosen, levels=levels, types=chosen['types'], charges=chosen['charges'],
                notes=chosen['notes'], param_notes=param_notes, frcmod=frcmod, uncovered=uncovered,
                cof_sets=[s['name'] for s in sets],
                paired_type_breaks=[dict(atom=i + 1, type=t, double_bonds_to=[f'{k + 1} {u}' for k, u in d])
                                    for i, t, d in breaks],
                cof_replaced=substituted)


def leap_errors(log):
    """LEaP's error messages with their text: LEaP prints 'Error!' on one line and the
    reason ('Could not find angle parameter: ca - cd - nc') on the following ones."""
    lines = log.splitlines()
    out = []
    for k, line in enumerate(lines):
        if re.search(r'\bError!?\s*$', line.strip()) or line.strip().startswith('FATAL'):
            nxt = next((l.strip() for l in lines[k + 1:k + 3] if l.strip()), '')
            out.append(nxt if nxt and 'Error' not in nxt else line.strip())
        elif re.search(r'could not find|unknown|does not have a type|fatal', line, re.I):
            out.append(line.strip())
    seen = []
    for e in out:                       # unique, in order
        if e not in seen:
            seen.append(e)
    return seen or [l.strip() for l in lines if 'error' in l.lower()]


def build_topology(work, cell, classes, types, charges, bonds, residue, frcmod, uncovered=()):
    """periodic.mol2 -> tleap -> prmtop/inpcrd in `work`, and the bond-length check
    at this geometry. `frcmod` is relative to `work`; the bonded parameters never change.
    `uncovered`: the cell's bonded terms absent from the fragment (term_coverage), which
    explain a LEaP failure on missing parameters."""
    side = np.diag(cell.M)
    F.write_mol2(work / 'periodic.mol2', 'PERIODIC', residue, cell.el, cell.xyz, types, charges, bonds)
    (work / 'tleap.in').write_text(F.leap_input('periodic.mol2', frcmod, side,
                                                f'{residue}.prmtop', f'{residue}.inpcrd', residue))
    _run(['tleap', '-f', 'tleap.in'], work, 'tleap.log')
    log = (work / 'tleap.log').read_text()
    match = re.search(r'Errors\s*=\s*(\d+)\s*;\s*Warnings\s*=\s*(\d+)', log)
    prmtop, inpcrd = work / f'{residue}.prmtop', work / f'{residue}.inpcrd'
    if not match or int(match.group(1)) or not prmtop.is_file():
        errors = leap_errors(log)
        missing = any(re.search(r'could not find|no torsion terms', e, re.I) for e in errors)
        raise AgentError('LEaP reported errors while building the periodic topology.', stage='topology',
                         where=work / 'tleap.log', details=errors[:8],
                         fix=(f'{len(uncovered)} bonded term(s) of the cell have type combinations the fragment '
                              'does not contain: no per-atom typing of the cell reproduced the bond environments '
                              'of the fragment, so its types are per class. A larger fragment (a bigger supercell '
                              'or cut shell) may show the missing environments.') if missing and uncovered else None)
    rows, warnings = F.bond_length_check(prmtop, cell, classes)
    return dict(prmtop=prmtop, inpcrd=inpcrd, tleap_warnings=int(match.group(2)),
                bond_rows=rows, bond_warnings=warnings)


def _export(prmtop, inpcrd, out):
    from .dynemol_ff import export_dynemol          # needs parmed
    return export_dynemol(prmtop, inpcrd, out)


def write_inputs(work, cell, types, residue, prmtop, inpcrd, temperature, cutoff, damping, periodic, *,
                 velocities=None, duration_ps=2.0, dt_fs=0.2, tau_t_ps=0.1):
    """Dynemol force field, input.pdb and card.inpt in `work` (plus velocity_MM.inpt
    when velocities are given), validated as a framework run."""
    from .card_validation import validate_card
    try:
        psf, prm, _template = _export(prmtop, inpcrd, work / 'forcefield')
    except (ValueError, NotImplementedError) as exc:
        raise exc if isinstance(exc, AgentError) else AgentError(
            str(exc), stage='forcefield_export', where=prmtop) from None
    pdb, card = work / 'input.pdb', work / 'card.inpt'
    write_dynemol_pdb(pdb, cell, types, residue)
    write_framework_card(card, residue, cell.n, temperature, cutoff, damping, periodic,
                         dt_fs=dt_fs, duration_ps=duration_ps, tau_t_ps=tau_t_ps,
                         read_velocities=velocities is not None)
    vel = None
    if velocities is not None:
        vel = work / 'velocity_MM.inpt'
        write_velocities(vel, velocities)
    result = validate_card(card, pdb, vel, system_kind='framework')
    if not result.ok:
        raise AgentError('Card validation failed.', stage='card', where=card, details=result.errors)
    return dict(psf=psf, prm=prm, pdb=pdb, card=card, velocities=vel, validation=result)


def _prepare(root, source, big, notes, reps, cutoff, damping, notes_e, structure, residue,
             temperature, periodic, seed, recharge=0, launcher=None, anneal_settings=None,
             cof_parameters=True, expand_cell=0.):
    side = np.diag(big.M)
    nb = F.bond_graph(big)
    F.check_valence(big, nb)
    classes = F.symmetry_classes(big.el, nb)
    bonds = F.periodic_bonds(nb)
    crossing = sum(1 for i in range(big.n) for j, s in nb[i] if i < j and any(s))

    # ---- fragment, types, charges and bonded parameters (once)
    root.mkdir(parents=True)
    amber = root / 'amber'
    amber.mkdir()
    par = parameterize(big, nb, classes, bonds, amber, cof_parameters)
    chosen, frag, types, charges, notes_q = (par['chosen'], par['chosen']['frag'], par['types'],
                                             par['charges'], par['notes'])
    fc = Counter(frag['el'])

    # ---- periodic topology and Dynemol inputs
    top = build_topology(amber, big, classes, types, charges, bonds, residue, 'fragment.frcmod',
                         uncovered=par['uncovered'])
    prmtop, inpcrd, bond_rows, bond_warnings = top['prmtop'], top['inpcrd'], top['bond_rows'], top['bond_warnings']
    used = F.read_prmtop(prmtop)['terms']        # report only estimated terms the cell uses
    frcmod = par['frcmod']
    penalties = [p for p in F.frcmod_penalties(frcmod) if F.term_used(p['term'], p['section'], used)]

    # ---- relax the framework at the fixed cell, then recharge at the relaxed geometry
    A = anneal_settings or AnnealSettings()
    if seed is None:
        seed = int.from_bytes(__import__('os').urandom(4), 'little')
    cell, annealing, recharges, notes_a = big, [], [], []
    for k in range(1, recharge + 1):
        work = root / f'anneal_{k:02d}'
        work.mkdir()
        inp = write_inputs(work, F.fold(cell, periodic), types, residue, prmtop, inpcrd, 0., cutoff, damping,
                           periodic, duration_ps=A.chunk_ps, dt_fs=A.dt_fs, tau_t_ps=A.thermostat_ps)
        print(f'    anneal {k}: Dynemol NVT at 0 K (Berendsen, tau {A.thermostat_ps:g} ps in the first chunk, '
              f'{A.thermostat_later_ps:g} ps after; dt {A.dt_fs:g} fs), '
              f'chunks of {A.chunk_ps:g} ps, from a start displaced by {A.displacement_A:g} A (rms per component) ...',
              flush=True)
        cell, rec = anneal(work, cell, nb, types, residue, [inp['prm'], inp['psf']], launcher, periodic, A,
                           seed=(seed + k) % 2**32)
        rec['directory'] = work.name
        annealing.append(rec)
        last = rec['chunks'][-1]['local_change']
        print(f'    anneal {k}: {len(rec["chunks"])} chunk(s), E pot {1000*rec["energy_change_eV_per_atom"]:+.3f} '
              f'meV/atom, last chunk {1000*rec["last_change_eV_per_atom"]:+.4f} meV/atom; local geometry over the '
              f'last chunk: bonds {last["bond_A"]:.4f} A, angles {last["angle_deg"]:.2f} deg, torsions '
              f'{last["torsion_deg"]:.2f} deg' + (f'; settled ({rec["stopped_by"]})' if rec['converged'] else '')
              + ('' if rec['converged'] else f'  WARNING: not converged within {A.max_chunks} chunks'),
              flush=True)
        if not rec['converged']:
            notes_a.append(f'WARNING: annealing pass {k} stopped at {A.max_chunks} chunks; last chunk '
                                 f'{1000*rec["last_change_eV_per_atom"]:+.4f} meV/atom')
        new, notes_new, rq = recharge_fragment(amber / f'recharge_{k:02d}', cell, nb, classes, chosen, types)
        top = build_topology(amber / f'recharge_{k:02d}', cell, classes, types, new, bonds, residue,
                             '../fragment.frcmod')
        prmtop, inpcrd, bond_rows, bond_warnings = top['prmtop'], top['inpcrd'], top['bond_rows'], top['bond_warnings']
        dq = np.abs(new - charges)
        angle, quad = F.torsion_change(big, cell, nb)
        tilt, ring = F.ring_tilt_change(big, cell, nb)
        rq.update(pass_=k, max_charge_change_e=float(dq.max()), rms_charge_change_e=float(np.sqrt(np.mean(dq**2))),
                  largest_torsion_change_deg=angle, torsion_atoms=list(quad) if quad else None,
                  largest_ring_tilt_change_deg=tilt, ring_atoms=ring)
        rq['pass'] = rq.pop('pass_')
        recharges.append(rq)
        charges, notes_q = new, notes_new
        print(f'    recharge {k}: residual {rq["residual_e_per_atom"]:+.5f} e/atom; charge change max '
              f'{rq["max_charge_change_e"]:.4f} e, rms {rq["rms_charge_change_e"]:.4f} e; largest change from the '
              f'input: torsion {angle:.1f} deg, ring tilt {tilt:.1f} deg', flush=True)
        if rq['max_charge_change_e'] < RECHARGE_LIMIT_E:
            break
    geometry_change = None
    if recharges:
        geometry_change = dict(F.heavy_bond_change(big, cell, nb), note_above_A=INPUT_RELAX_NOTE_A)
        print(f'    input geometry: heavy-atom bonds changed by rms {geometry_change["rms_A"]:.3f} A '
              f'(largest {geometry_change["max_A"]:.3f} A) on relaxing', flush=True)
        if geometry_change['rms_A'] > INPUT_RELAX_NOTE_A:
            notes_a.append(f'NOTE: heavy-atom bonds changed by rms {geometry_change["rms_A"]:.3f} A on relaxing '
                           f'(a DFT-relaxed input changes by about 0.01 A); the input may not be relaxed '
                           f'(e.g. an idealized CIF geometry)')
        last_dq = recharges[-1]['max_charge_change_e']
        if last_dq > RECHARGE_SUGGEST_E:
            notes_a.append(f'NOTE: the last recharge changed a charge by {last_dq:.3f} e; the last annealing ran '
                           f'with the earlier charges, so consider --recharge {len(recharges) + 1} to check that '
                           f'geometry and charges are consistent')
    wave = F.layer_wave(cell, periodic)
    if wave and wave['amplitude_A'] > F.LAYER_WAVE_NOTE_A:
        notes_a.append(f'NOTE: the layer bends in a wave of amplitude {wave["amplitude_A"]:.2f} A and wavelength '
                       f'{wave["wavelength_A"]:.0f} A. A free-standing layer held at a cell slightly smaller than its '
                       'GAFF2 lattice buckles this way (N3-COF: 2.4 A at the PBE0 cell, flat with a and b 1% longer)'
                       + (f'; this run is already expanded by {expand_cell:g}%' if expand_cell else
                          '; to check, prepare it again with --expand-cell 1: if the wave goes, it comes from the cell'))
    notes_q = notes_q + par['param_notes'] + notes_a     # charge notes are replaced by each recharge pass
    inputs = write_inputs(root, F.fold(cell, periodic), types, residue, prmtop, inpcrd, temperature, cutoff,
                          damping, periodic, velocities=F.maxwell_boltzmann(big.el, temperature, seed))
    psf, prm, structure_pdb, card, velocities, result = (inputs[k] for k in
                                                         ('psf', 'prm', 'pdb', 'card', 'velocities', 'validation'))
    match = top['tleap_warnings']

    mass = sum(MASS[e] for e in big.el)
    per = [side[k] for k in range(3) if periodic[k]]
    if len(per) == 3:
        density = dict(density_g_cm3=mass / NA / (float(np.prod(side)) * 1e-24))
    elif len(per) == 2:
        density = dict(areal_density_mg_m2=mass / NA * 1e3 / (float(np.prod(per)) * 1e-20))
    else:
        density = dict(linear_density_g_mol_per_A=mass / float(per[0]))
    (L0, ang0) = source.lengths_angles()
    manifest = dict(
        kind='framework', residue=residue, structure_source=str(Path(structure).resolve()),
        source_cell=dict(lengths_A=L0, angles_deg=ang0, atoms=source.n),
        conversion=notes, cell_expansion_percent=expand_cell, supercell=list(reps), atoms=big.n,
        elements=dict(Counter(big.el)), box_A=side.tolist(), periodic=list(periodic),
        **density, mass_g_mol=mass, velocities=dict(file='velocity_MM.inpt', distribution='Maxwell-Boltzmann',
                                                     temperature_K=temperature, seed=seed),
        bonds=len(bonds), bonds_across_boundary=crossing, symmetry_classes=len(set(classes)),
        fragment=dict(atoms=len(frag['el']), caps=frag['caps'], cap_shell=chosen['shell'],
                      elements=dict(fc), directory=chosen['work'].name),
        charge_convergence=dict(limit_e_per_atom=chosen['limit'], levels=chosen['levels']),
        geometry='relaxed in Dynemol at the fixed cell (anneal)' if recharges else 'input',
        geometry_change=geometry_change, layer_wave=wave,
        annealing=annealing, recharge=dict(passes_requested=recharge, limit_e=RECHARGE_LIMIT_E,
                                                  suggest_another_above_e=RECHARGE_SUGGEST_E, passes=recharges),
        charge_transfer=notes_q, net_charge=float(np.sum(charges)),
        checks=dict(type_pairs='pass', paired_type_breaks=par['paired_type_breaks'],
                    bond_lengths=bond_rows, bond_length_warnings=bond_warnings,
                    bond_length_limit_A=F.BOND_LENGTH_WARNING_A, parmchk2_penalties=penalties,
                    penalty_threshold=F.PENALTY_REPORT),
        cof_parameters=dict(applied=bool(cof_parameters), sets=par['cof_sets'], replaced=par['cof_replaced']),
        tleap_warning_count=match, card_warnings=list(result.warnings),
        temperature_K=temperature, ensemble='NVT', cutoff_radius_A=cutoff,
        damping_wolf_per_A=damping, electrostatics_choice=notes_e, forcefield_files=['input.prm', psf.name],
        files={str(p.relative_to(root)): checksum(p) for p in
               (structure_pdb, card, velocities, psf, prm, prmtop, inpcrd, prmtop.parent / 'fragment_bcc.mol2',
                amber / 'fragment.frcmod', prmtop.parent / 'periodic.mol2', prmtop.parent / 'tleap.in')})
    (root / 'preparation.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for label, value in [
            ('cell', f'{source.n} atoms, a {L0[0]:.3f} b {L0[1]:.3f} c {L0[2]:.3f} A, '
                     f'alpha {ang0[0]:.2f} beta {ang0[1]:.2f} gamma {ang0[2]:.2f}'),
            *[('', n) for n in notes],
            ('box', f'{" x ".join(f"{x:.3f}" for x in side)} A, supercell '
                    f'{"x".join(map(str, reps))}, {big.n} atoms, PBC {list(periodic)}'),
            ('bonds', f'{len(bonds)} ({crossing} across the boundary), '
                      f'{len(set(classes))} symmetry classes'),
            ('charges', notes_q[0]),
            *[('', n) for n in notes_q[1:]],
            ('bond types', 'every cell bond type pair occurs in the fragment interior'),
            ('bond lengths', f'GAFF2 r0 vs {"relaxed" if recharges else "reference"}: largest |r0 - r| '
                             f'{max(abs(r["r0_minus_reference_A"]) for r in bond_rows):.3f} A '
                             f'({len(bond_warnings)} above {F.BOND_LENGTH_WARNING_A:g} A)'),
            *[('', 'WARNING: ' + w) for w in bond_warnings],
            *([('layer wave', f'amplitude {wave["amplitude_A"]:.2f} A, wavelength {wave["wavelength_A"]:.1f} A '
                              f'({100 * wave["share"]:.0f}% of the heights; heights rms {wave["height_rms_A"]:.2f} A)'
                              if wave['wave_vector'] else 'flat')] if wave else []),
            ('estimated terms', f'{len(penalties)} parmchk2 term(s) with penalty > {F.PENALTY_REPORT:g}'
                                + (' (worst first; all in the record):' if penalties else '')),
            *[('', f'{p["section"].lower():<9}{p["term"]:<16}penalty {p["penalty"]:>6.1f}, from {p["source"]}')
              for p in penalties[:6]],
            ('COF parameters', (f'{len(par["cof_replaced"])} torsion type(s) from '
                                + (', '.join(sorted({r['source'].split()[0] for r in par['cof_replaced']}))
                                   or 'no set (none matches)') + ' (dynemol_agent/data/cof)')
                               if cof_parameters else 'off (--no-cof-parameters): GAFF2/parmchk2 terms only'),
            ('electrostatics', notes_e[0]),
            *[('', n) for n in notes_e[1:]],
            ('ensemble', f'NVT {temperature:g} K; Maxwell-Boltzmann velocities, seed {seed}'),
            ('record', report.short(root / 'preparation.json'))]:
        print(f'    {label:<19}{value}', flush=True)
    return manifest
