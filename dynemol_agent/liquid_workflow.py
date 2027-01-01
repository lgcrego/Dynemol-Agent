"""Stagewise preparation, relaxation and thermalization for Dynemol: liquids and
solutions (prepare, relax, relax-internal-T, thermalize) and periodic covalent
frameworks (prepare-framework, then relax and thermalize in NVT). run-all runs the
phases in order and resumes after the last finished one.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import shutil
from datetime import datetime

from . import report
from .errors import AgentError, report_failure

NA = 6.02214076e23
# Wolf electrostatics defaults (Dynemol card: cutoff_radius in A, damping_Wolf in 1/A).
DEFAULT_CUTOFF_A = 10.0
DEFAULT_DAMPING_WOLF = 0.25
# Validated parameter overrides kept in the repository, keyed by residue name.
OVERRIDE_LIBRARY = Path(__file__).resolve().parents[1]/'overrides'


def box_length(count, mass, density):
    if not isinstance(count, int) or count < 2 or not all(
            math.isfinite(x) and x > 0 for x in (mass, density)):
        raise ValueError('Require at least two molecules, positive mass and density')
    return (count * mass * 1e24 / (density * NA)) ** (1 / 3)


def atom_records(path):
    return [s for s in Path(path).read_text().splitlines()
            if s.startswith(('ATOM  ', 'HETATM'))]


def atom_signature(line):
    return line[12:16].strip(), line[76:78].strip().upper()


def validate_packing(path, template, residue, count, tolerance, box):
    from .pdb_utils import check_intermolecular_distances
    atoms, single = atom_records(path), atom_records(template)
    if not single or len(atoms) != count * len(single):
        raise ValueError('Unexpected packed atom count')
    wanted = [atom_signature(a) for a in single]
    seen = set()
    for i in range(count):
        group = atoms[i*len(single):(i+1)*len(single)]
        ids = {(a[17:20].strip(), int(a[22:29])) for a in group}
        if len(ids) != 1 or next(iter(ids))[0] != residue or seen.intersection(ids):
            raise ValueError('Incorrect residue identity or numbering in packed structure')
        seen.update(ids)
        if [atom_signature(a) for a in group] != wanted:
            raise ValueError('Packed atom order or type differs from topology template')
        for a in group:
            if not all(math.isfinite(float(a[j:j+8])) for j in (30, 38, 46)):
                raise ValueError('Nonfinite packed coordinate')
    distances = check_intermolecular_distances(path, box, periodic=True)
    # Allow 0.004 A for PDB coordinate and cell rounding only.
    if distances['minimum_distance'] < tolerance - 0.004:
        raise ValueError(f'Packed minimum distance violates tolerance: {distances}')
    return distances


def check_electrostatics(cutoff, damping):
    """Validate cutoff_radius and damping_Wolf; print alpha*Rc and erfc(alpha*Rc) for the record."""
    if not (math.isfinite(cutoff) and cutoff > 0):
        raise AgentError(f'--cutoff must be a positive number of angstrom (got {cutoff}).', stage='input')
    if not (math.isfinite(damping) and damping >= 0):
        raise AgentError(f'--damping-wolf must be zero or a positive number in 1/A (got {damping}).',
                         stage='input')
    x = damping * cutoff
    report.out(f'    {"electrostatics":<19}Wolf, cutoff {cutoff:g} A, damping {damping:g} 1/A '
               f'(alpha*Rc {x:.3g}, erfc {math.erfc(x):.2g})')


def card_real(x):
    """Real number in Dynemol card syntax, e.g. 11.d0, 0.2d0."""
    text = format(float(x), '.10g')
    if 'e' in text:
        return text.replace('e', 'd')
    return (text if '.' in text else text + '.') + 'd0'


def write_card(path, residue, count, atoms, temperature, pressure,
               cutoff=DEFAULT_CUTOFF_A, damping=DEFAULT_DAMPING_WOLF):
    Path(path).write_text(f'''DRIVER = MM_Dynamics
file_type = structure
file_format = pdb
t_i = 0.d0
t_f = 0.01
n_t = 1000
PBC = [ 1 , 1 , 1 ]
N_of_species = 1
N_of_molecules = {count}
species(1) % residue = {residue}
species(1) % N_of_molecules = {count}
species(1) % N_of_atoms = {atoms}
species(1) % flex = true
thermostat = Berendsen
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
''')


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_frcmods(sources, amber):
    """Copy explicit overrides in caller order; use safe LEaP filenames."""
    entries = []
    for i, source in enumerate(sources, 1):
        source = Path(source).resolve(strict=True)
        if not source.is_file() or not source.stat().st_size:
            raise ValueError(f'Expected a nonempty supplementary parameter file: {source}')
        target = amber / f'override_{i:03d}.frcmod'
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        entries.append(dict(source=str(source), file=str(target.relative_to(amber.parent)),
                            sha256=checksum(target)))
        print(f'Explicit user-supplied force-field override: {source} -> {target}', flush=True)
    return entries


def leap_script(residue, mol2, frcmod, overrides):
    lines = ['source leaprc.gaff2', f'mol = loadmol2 {mol2.name}',
             f'loadamberparams {frcmod.name}']
    lines.extend(f'loadamberparams {Path(entry["file"]).name}' for entry in overrides)
    lines.extend(['check mol', f'saveamberparm mol {residue}.prmtop {residue}.inpcrd', 'quit'])
    return '\n'.join(lines) + '\n'


def check_single_molecule_pdb(source, fix_missing_elements=None):
    """Atom records of a one-molecule PDB, or an AgentError naming the offending lines.

    Every atom record must carry its atom type (columns 13-16) and chemical symbol
    (columns 77-78).
    """
    stage = 'input_structure'
    fix_regen = ('give a PDB with atom types in columns 13-16 and chemical symbols in 77-78, or let '
                 'the agent build the molecule: --component RES COUNT (from its PSF)')
    numbered = [(i, s) for i, s in enumerate(Path(source).read_text().splitlines(), 1)
                if s.startswith(('ATOM  ', 'HETATM'))]
    if not numbered:
        raise AgentError('The PDB file has no ATOM or HETATM records.', stage=stage,
                         where=source, fix=fix_regen)
    # Fixed columns first: a shifted record also misplaces the chemical symbol.
    shifted = []
    for i, s in numbered:
        try:
            if not all(math.isfinite(float(s[j:j+8])) for j in (30, 38, 46)):
                raise ValueError
        except ValueError:
            shifted.append((i, s))
    if shifted:
        raise AgentError(f'{len(shifted)} atom record(s) have no coordinates in PDB columns 31-38, '
                         '39-46, 47-54 (fields shifted?).', stage=stage, where=source,
                         details=[f'line {i}: {s.rstrip()}' for i, s in shifted[:5]],
                         fix='write x, y, z as %8.3f starting at column 31; Packmol and Dynemol '
                             'read fixed columns.')
    missing = [(i, s) for i, s in numbered if not s[76:78].strip()]
    if missing:
        raise AgentError(
            f'{len(missing)} of {len(numbered)} atom records have no chemical symbol '
            '(PDB columns 77-78).', stage=stage, where=source,
            details=[f'line {i}: {s.rstrip()}' for i, s in missing[:5]]
                    + (['...'] if len(missing) > 5 else []),
            fix=fix_missing_elements or f'{fix_regen}; or add the element symbols to columns 77-78.')
    residues = sorted({(s[17:20].strip(), s[21:27].strip()) for _, s in numbered})
    if len(residues) != 1:
        raise AgentError(f'Expected one molecule (one residue); found {len(residues)}.',
                         stage=stage, where=source,
                         details=[f'residue {n} {r}' for n, r in residues[:5]]
                                 + (['...'] if len(residues) > 5 else []),
                         fix='give a PDB containing a single molecule.')
    if len(numbered) > 1 and not any(s[76:78].strip().upper() == 'H' for _, s in numbered):
        print(f'NOTE: {source} has no hydrogen atoms; this is correct only for molecules '
              'without hydrogens (e.g. CCl4). Hydrogens are never added here.', flush=True)
    return [s for _, s in numbered]


def known_override(residue, frcmods):
    """Repository override for this residue that was not already supplied, if any."""
    path = OVERRIDE_LIBRARY/f'{residue}.frcmod'
    if not path.is_file() or path.resolve() in {Path(f).resolve() for f in frcmods}:
        return None
    return path


def prepare(smiles, output, *, residue, count, density, temperature=300.,
            pressure=1., tolerance=2., seed=12345, expected_formula=None, frcmods=(),
            cutoff=DEFAULT_CUTOFF_A, damping=DEFAULT_DAMPING_WOLF):
    """Mode 1: one neutral molecule from SMILES -> RDKit -> GAFF2/AM1-BCC -> Dynemol FF -> Packmol."""
    from .smiles_to_pdb import canonical_smiles, smiles_to_structure
    root = Path(output).resolve()
    if root.exists():
        raise AgentError('The output directory already exists; preparation never overwrites a run.',
                         stage='input', where=root,
                         fix=f'remove it (rm -rf {root}) or choose another --output.')
    if not re.fullmatch(r'[A-Z][A-Z0-9]{2}', residue) or residue == 'HOH':
        raise AgentError(f'Invalid residue name {residue!r}.', stage='input',
                         fix='use three uppercase letters or digits, starting with a letter '
                             '(HOH is reserved for the DWFF water model).')
    for name, x in (('--density', density), ('--temperature', temperature),
                    ('--tolerance', tolerance)):
        if not (math.isfinite(x) and x > 0):
            raise AgentError(f'{name} must be a positive number (got {x}).', stage='input')
    if not math.isfinite(pressure):
        raise AgentError(f'--pressure must be a finite number (got {pressure}).', stage='input')
    if not 2 <= count <= 9999:
        raise AgentError(f'--count must be between 2 and 9999 (got {count}).', stage='input')
    if not 1 <= seed <= 2147483647:
        raise AgentError(f'--seed must be between 1 and 2147483647 (got {seed}).', stage='input')
    check_electrostatics(cutoff, damping)
    for f in frcmods:
        if not Path(f).is_file():
            raise AgentError('Parameter override file not found.', stage='input', where=f,
                             fix='check the --frcmod path.')
    frcmods = tuple(Path(f).resolve() for f in frcmods)
    canonical = canonical_smiles(smiles)          # fails fast, before anything is written
    root.mkdir(parents=True)
    built = smiles_to_structure(smiles, residue, root/'templates', seed=seed)
    source = Path(built['pdb'])
    print(f'    {residue:<4s} from SMILES: {built["formula"]}, {canonical}, {built["geometry_method"]}',
          flush=True)
    original = check_single_molecule_pdb(source)
    if expected_formula is not None:
        found = Counter(a[76:78].strip().upper() for a in original)
        if found != Counter(expected_formula):
            fmt = lambda c: ''.join(f'{e.capitalize()}{n if n > 1 else ""}' for e, n in sorted(c.items()))
            raise AgentError(f'The SMILES gives {fmt(found)}, but --formula says {fmt(expected_formula)}.',
                             stage='composition', where=source,
                             fix='check the SMILES and the --formula value.')
    # Heavy imports only after the cheap input checks have passed.
    from .ambertools import parameterize_molecule, run_command
    from .pdb_utils import prepare_for_antechamber, convert_to_dynemol
    from .dynemol_ff import export_dynemol
    from .packmol import generate_structure
    from .card_validation import validate_card
    import parmed as pmd
    amber = root/'amber'
    amber.mkdir()
    original_elements = Counter(a[76:78].strip().upper() for a in original)
    clean = prepare_for_antechamber(source, {}, amber/'molecule.pdb')
    mol2, frcmod = parameterize_molecule(clean, residue, amber, net_charge=0,
                                       multiplicity=1, charge_method='bcc', forcefield='gaff2')
    if 'ATTN' in frcmod.read_text().upper():
        raise AgentError('parmchk2 could not find reliable parameters for some terms (marked ATTN).',
                         stage='parameterization', where=frcmod,
                         details=[l.strip() for l in frcmod.read_text().splitlines()
                                  if 'ATTN' in l.upper()][:5],
                         fix='check the structure (bond orders, connectivity); if it is right, supply '
                             'validated parameters for these terms with --frcmod in a fresh --output.')
    leap = amber/'tleap.in'
    overrides = stage_frcmods(frcmods, amber)
    leap.write_text(leap_script(residue, mol2, frcmod, overrides))
    # Preserve provenance even if topology generation or conversion fails.
    (amber/'parameter_sources.json').write_text(json.dumps({
        'base_forcefield': 'gaff2', 'generated_frcmod': {
            'file': str(frcmod.relative_to(root)), 'sha256': checksum(frcmod)},
        'overrides': overrides, 'tleap_input_sha256': checksum(leap)}, indent=2)+'\n')
    run_command(['tleap', '-f', leap.name], amber, 'tleap.log')
    log = (amber/'tleap.log').read_text()
    match = re.search(r'Errors\s*=\s*(\d+)\s*;\s*Warnings\s*=\s*(\d+)', log)
    if not match or int(match.group(1)):
        raise AgentError('LEaP reported errors while building the topology.', stage='topology',
                         where=amber/'tleap.log',
                         details=[l.strip() for l in log.splitlines() if 'error' in l.lower()][:5],
                         fix='read tleap.log; missing parameters are usually solved with a validated --frcmod.')
    prmtop, inpcrd = amber/f'{residue}.prmtop', amber/f'{residue}.inpcrd'
    topology = pmd.load_file(str(prmtop), xyz=str(inpcrd))
    if len(topology.residues) != 1 or topology.residues[0].name.upper() != residue:
        raise ValueError('Unexpected Amber residue')
    elements = Counter(pmd.periodic_table.Element[a.atomic_number].upper() for a in topology.atoms)
    if elements != original_elements or len(topology.atoms) != len(original):
        raise ValueError('Element composition changed during parameterization')
    if any(not math.isfinite(a.mass) or a.mass <= 0 or not math.isfinite(a.charge) for a in topology.atoms):
        raise ValueError('Invalid atomic mass or charge')
    charge = sum(a.charge for a in topology.atoms)
    if abs(charge) > 1e-4:
        raise AgentError(f'The molecule has net charge {charge:+.4f} e; only neutral molecules are supported here.',
                         stage='composition', where=source,
                         fix='charged species, ions and radicals need user-provided force fields (Mode 2).')
    mass = sum(a.mass for a in topology.atoms)
    atoms = len(topology.atoms)
    if count * atoms > 99999:
        raise ValueError('PDB atom serial field would overflow')
    length = box_length(count, mass, density)
    # Use the same cell in Packmol and in the rounded PDB CRYST1 record.
    side = round(length, 3)
    if side <= 2*cutoff or side >= 100.0:
        lo = math.floor((2*cutoff)**3 * density * NA / (mass * 1e24)) + 1
        hi = math.ceil(100.0**3 * density * NA / (mass * 1e24)) - 1
        raise AgentError(f'{count} molecules give a {side:.2f} A box; it must be between {2*cutoff:g} and '
                         f'100 A (the {cutoff:g} A cutoff must stay below half the box; PDB reader limit).',
                         stage='box', fix=f'use --count between {lo} and {hi} at this density, '
                                          'or a shorter --cutoff.')
    box = (side,)*3
    ffdir = root/'forcefield'
    try:
        psf, prm, template = export_dynemol(prmtop, inpcrd, ffdir)
    except (ValueError, NotImplementedError) as exc:
        if not isinstance(exc, AgentError):
            exc = AgentError(str(exc), stage='forcefield_export', where=f'Amber topology {prmtop}')
        library = known_override(residue, frcmods)
        if library is not None:
            note = library.read_text().splitlines()[0].strip()
            exc.fix = (f'a validated override for {residue} is in the repository: '
                       f'--frcmod {library} ({note}). Prepare again in a fresh --output.')
        failure_record = root/'preparation_failure.json'
        failure_record.write_text(json.dumps(dict(exc.as_dict(), source=str(prmtop),
            topology_sha256=checksum(prmtop), error_type=type(exc).__name__,
            parameter_sources='amber/parameter_sources.json'), indent=2)+'\n')
        exc.details += (f'Diagnostic: {failure_record}',)
        raise exc
    # Preserve the converter's unsupported-interaction checks unchanged.
    packed = generate_structure({template: count}, box, root/'packing',
                                tolerance=tolerance, seed=seed, periodic=True)
    mapping = {}
    for a in atom_records(template):
        typ, element = atom_signature(a)
        if not element or (typ in mapping and mapping[typ] != element):
            raise ValueError('Inconsistent element for atom type')
        mapping[typ] = element
    structure = convert_to_dynemol(packed, box, mapping, root/'input.pdb')
    distances = validate_packing(structure, template, residue, count, tolerance, box)
    card = root/'card.inpt'
    write_card(card, residue, count, atoms, temperature, pressure, cutoff, damping)
    result = validate_card(card, structure, system_kind='periodic')
    if not result.ok:
        raise ValueError('Card validation failed: ' + '; '.join(result.errors))
    files = [structure, card, psf, prm, template, prmtop, inpcrd, mol2, frcmod, leap,
             amber/'parameter_sources.json', source, Path(built['sdf'])] + [root/e['file'] for e in overrides]
    manifest = dict(residue=residue, count=count, atoms_per_molecule=atoms,
                    smiles=smiles, canonical_smiles=canonical,
                    structure_source=dict(method=built['geometry_method'], rdkit_version=built['rdkit_version'],
                                          seed=built['seed'], pdb='templates/'+source.name,
                                          sdf='templates/'+Path(built['sdf']).name),
                    elements=dict(elements), mass_g_mol=mass, net_charge=charge,
                    reference_density_g_cm3=density, box_A=box,
                    realized_density_g_cm3=count*mass*1e24/(NA*side**3),
                    temperature_K=temperature, pressure_atm=pressure,
                    cutoff_radius_A=cutoff, damping_wolf_per_A=damping,
                    packing_tolerance_A=tolerance, packing_seed=seed,
                    distances=distances, tleap_warning_count=int(match.group(2)),
                    card_warnings=list(result.warnings), supplementary_frcmods=overrides,
                    files={str(p.relative_to(root)):checksum(p) for p in files})
    (root/'preparation.json').write_text(json.dumps(manifest, indent=2)+'\n')
    report.preparation(manifest, root)
    return manifest


def forcefield_names(m):
    """input.prm and the PSF files of a preparation manifest (Mode 1 or Mode 2)."""
    return list(m.get('forcefield_files') or ['input.prm', f"{m['residue']}.psf"])


def load_preparation(root):
    manifest = json.loads((root/'preparation.json').read_text())
    for name, digest in manifest['files'].items():
        if checksum(root/name) != digest:
            raise ValueError(f'Prepared input changed: {name}')
    return manifest


def relax(root, launcher, warm_start=True, warm_start_seed=20261212):
    """Preliminary relaxation. With warm_start, stage_01 reads velocities that put both
    centre-of-mass and internal motion at the bath temperature (RUN/warm_start/);
    otherwise Dynemol generates them (Tests 43-45: internal temperature 13-46 K at start)."""
    from .workflow import Stage, run_workflow
    m = load_preparation(root)
    velocities = None
    if warm_start:
        from .relax_internal_T import write_warm_start
        import hashlib
        out = root/'warm_start'
        if out.exists():   # relaxation rerun after a failure: reuse the recorded velocities
            warm = json.loads((out/'warm_start.json').read_text())
            velocities = out/'velocity_MM.inpt'
            if (hashlib.sha256(velocities.read_bytes()).hexdigest() != warm['sha256']
                    or warm['temperature_K'] != float(m['temperature_K'])):
                raise ValueError(f'{out} does not match its warm_start.json or the run temperature')
        else:
            velocities, warm = write_warm_start(root, out, float(m['temperature_K']), warm_start_seed)
        t = warm['temperatures_K']
        internal = (f"internal {t['internal_K']:.1f} K" if t.get('internal_K') is not None
                    else 'no internal motion (every thermal group is an atom)')
        print(f"Warm start: COM {t['com_K']:.1f} K, {internal} ({velocities})", flush=True)
    # Same first four preliminary stages as Test 26, not a glycerol-specific fit.
    # stage_04 shortened from 20 to 5 ps (Test 43, rigid-molecule barostat): density,
    # COM temperature and pressure plateau within 2 ps; the remaining slow drift is the
    # internal temperature, which relax-internal-T corrects directly.
    settings = [
        ('stage_01_quench', .01, 1000, .00005, .00005),
        ('stage_02_relaxation', 1., 20000, .001, .001),
        ('stage_03_density', 10., 100000, .01, .0005),
        ('stage_04_stabilize', 5., 50000, .01, .005),
    ]
    protocol = [Stage(name, duration, steps, dict(thermal_relaxation_time=tt,
                pressure_relaxation_time=tp, MM_log_step=100, MM_frame_step=1000))
                for name, duration, steps, tt, tp in settings]
    return run_workflow(root/'relaxation', root/'input.pdb',
                        [root/'forcefield'/n for n in forcefield_names(m)],
                        root/'card.inpt', protocol, system_kind='periodic', launcher=launcher,
                        initial_velocities=velocities)


def relaxation_endpoint(root):
    history = json.loads((root/'relaxation/workflow_history.json').read_text())
    if len(history) != 4 or any(r['status'] != 'completed' or not r.get('simulation_validated') for r in history):
        raise ValueError('Preliminary relaxation not completed and validated')
    return root/'relaxation/stage_04_stabilize'


def relax_internal_t(root, launcher, dry_run, settings=None):
    """Internal-T relaxation between relaxation and thermalization (dynemol_agent.relax_internal_T)."""
    from .relax_internal_T import run_relax_internal_T, InternalTSettings
    m = load_preparation(root)
    if (root/'thermalization').exists():
        raise ValueError('Thermalization already started; relax-internal-T must precede it')
    settings = settings or InternalTSettings(temperature_K=float(m['temperature_K']))
    return run_relax_internal_T(relaxation_endpoint(root), root/'relax_internal_T',
                      forcefield_names(m), launcher=launcher,
                      settings=settings, dry_run=dry_run)


def thermalization_source(root):
    """Endpoint of relax-internal-T if it was run, otherwise the relaxation endpoint."""
    final = root/'relax_internal_T/final.json'
    if final.is_file():
        q = json.loads(final.read_text())
        if q.get('status') not in ('converged', 'not_required', 'max_cycles'):
            raise ValueError(f"Internal-T relaxation did not finish: {q.get('status')}")
        if q['status'] == 'max_cycles':
            print('WARNING: internal-T relaxation reached its cycle limit without meeting the tolerance; '
                  'thermalization continues from its last cycle.', flush=True)
        return Path(q['last_directory'])
    if (root/'relax_internal_T').exists():
        raise ValueError('relax_internal_T directory exists without final.json (failed or interrupted); inspect it')
    print('NOTE: no internal-T relaxation found; thermalizing from the relaxation endpoint.', flush=True)
    return relaxation_endpoint(root)


def thermalization_settings(production_check=True, extension_dt=None, extension_tau_p=None,
                            drift_significance=None):
    """Settings with optional trial changes to the extensions and the drift test.

    Extensions keep their duration (10 ps); a different time step changes the number of
    steps, and the log/frame strides are scaled so the sampling interval stays that of
    the pilot (the rolling window needs one sampling grid).
    """
    from dataclasses import replace
    from .equilibration import Criteria
    from .thermalization import Settings
    s = Settings(run_check=production_check)
    ext = s.extension
    if extension_dt is not None or extension_tau_p is not None:
        dt = ext.dt_fs if extension_dt is None else float(extension_dt)
        log = s.pilot.log_step*s.pilot.dt_fs/dt
        frame = s.pilot.frame_step*s.pilot.dt_fs/dt
        if not (dt > 0 and abs(log-round(log)) < 1e-9 and abs(frame-round(frame)) < 1e-9):
            raise AgentError(f'--extension-dt {dt:g} fs does not divide the pilot sampling interval '
                             f'({s.pilot.log_step*s.pilot.dt_fs/1000:g} ps).', stage='input')
        ext = replace(ext, dt_fs=dt, log_step=round(log), frame_step=round(frame),
                      barostat_ps=ext.barostat_ps if extension_tau_p is None else float(extension_tau_p))
        ext.steps()
    criteria = s.criteria
    if drift_significance is not None:
        if not drift_significance >= 0:
            raise AgentError('--drift-significance must be zero (off) or positive.', stage='input')
        criteria = replace(criteria, drift_significance=float(drift_significance))
    return replace(s, extension=ext, criteria=criteria)


def thermalize(root, launcher, dry_run, production_check=True, settings=None):
    """Pilot, extensions and production-coupling check (dynemol_agent.thermalization)."""
    from .thermalization import run_thermalization
    from .production_input import write_production_input
    m = load_preparation(root)
    result = run_thermalization(thermalization_source(root), root/'thermalization',
                                forcefield_names(m), launcher=launcher,
                                settings=settings or thermalization_settings(production_check),
                                dry_run=dry_run)
    if not dry_run:
        _hand_off(root, write_production_input)
    return result


def _hand_off(root, write):
    """Write the production input, or say in one line why it is withheld."""
    from .report import result_block
    try:
        write(root)
    except AgentError as exc:
        # Thermalization itself finished; only the hand-off is withheld.
        check_failed = 'did not pass' in exc.problem and 'check' in exc.problem
        result_block(header=False, rows=[('production input', 'not written: ' + (
            'the production check did not pass; review it before production' if check_failed
            else exc.problem + (f' {exc.fix}' if exc.fix else '')))])


def parse_formula(text):
    if not text:
        return None
    pairs = re.findall(r'([A-Z][a-z]?)(\d*)', text)
    if ''.join(e+n for e, n in pairs) != text:
        raise ValueError('Invalid molecular formula')
    formula = Counter()
    for e, n in pairs:
        formula[e.upper()] += int(n or '1')
    return formula


PHASES = ('prepare', 'relax', 'relax-internal-T', 'thermalize')


def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def is_framework(root):
    """True for a directory prepared by prepare-framework."""
    path = Path(root)/'preparation.json'
    return path.is_file() and json.loads(path.read_text()).get('kind') == 'framework'


def _phase_state(root, phase):
    """'done', 'pending' or raise for an existing but unfinished phase directory."""
    if phase == 'prepare':
        if (root/'preparation.json').is_file():
            return 'done'
        if root.exists():
            failure = root/'preparation_failure.json'
            raise AgentError('The output directory exists but holds no finished preparation '
                             '(no preparation.json).', stage='prepare', where=root,
                             details=[f'see {failure}'] if failure.is_file() else [],
                             fix=f'inspect it, then remove it (rm -rf {root}) or choose another --output.')
        return 'pending'
    if phase == 'relax':
        if not (root/'relaxation').exists():
            return 'pending'
        try:
            relaxation_endpoint(root)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f'{root/"relaxation"} is unfinished ({exc}); inspect it, '
                             'then move it aside to rerun relaxation') from exc
        return 'done'
    if phase == 'relax-internal-T':
        d = root/'relax_internal_T'
        if not d.exists():
            return 'pending'
        if not (d/'final.json').is_file():
            raise ValueError(f'{d} exists without final.json (failed or interrupted); '
                             'inspect it, then move it aside to rerun this phase')
        return 'done'
    d = root/'thermalization'
    if not d.exists():
        return 'pending'
    if not (d/'final_decision.json').is_file():
        if (d/'config.json').is_file():
            return 'resume'          # finished segments are reused by run_thermalization
        raise ValueError(f'{d} exists without final_decision.json; inspect it '
                         '(move it aside to rerun thermalization)')
    return 'done'


def run_all(root, *, launcher=None, prepare_kwargs=None, internal_settings=None,
            skip_internal_T=False, stop_after=None, warm_start=True, production_check=True,
            thermal_settings=None):
    """Run prepare -> relax -> relax-internal-T -> thermalize, skipping finished phases.

    Progress is recorded in RUN/pipeline.json. Rerunning the same command resumes after
    the last finished phase; an unfinished phase directory stops the pipeline.
    """
    root = Path(root).expanduser().resolve()
    if stop_after is not None and stop_after not in PHASES:
        raise ValueError(f'stop_after must be one of {PHASES}')
    if stop_after != 'prepare':
        from .dynemol import resolve_launcher
        launcher = resolve_launcher(launcher)        # fail before any work, not after preparation
    if is_framework(root):
        # prepare-framework run: NVT relax -> thermalize -> production input
        from .framework_thermalize import run_pipeline, summary
        if prepare_kwargs:
            raise ValueError(f'{root} holds a prepare-framework preparation; give only --output')
        if stop_after == 'prepare':
            return summary(root)
        return run_pipeline(root, launcher, stop_after=None if stop_after == 'relax-internal-T' else stop_after)
    log_path = root/'pipeline.json'
    log = json.loads(log_path.read_text()) if log_path.is_file() else []

    def record(entry):
        log.append(entry)
        if root.is_dir():
            log_path.write_text(json.dumps(log, indent=2)+'\n')

    for phase in PHASES:
        if phase == 'relax-internal-T' and skip_internal_T:
            report.section(f'{phase}: skipped (--skip-relax-internal-T)')
        elif _phase_state(root, phase) == 'done':
            if phase == 'prepare':
                m = load_preparation(root)
                if prepare_kwargs and prepare_kwargs.get('structure') is not None:
                    found = m.get('structure_sha256')
                    if found != checksum(Path(prepare_kwargs['structure']).expanduser()):
                        raise ValueError('Existing preparation was not made from this --structure file '
                                         f'(recorded: {m.get("structure_source")})')
                elif prepare_kwargs and 'components' in prepare_kwargs:
                    expected = dict(species=[[r, n] for r, _, n in prepare_kwargs['components']],
                                    reference_density_g_cm3=prepare_kwargs['density'])
                    found = dict(species=[[x['residue'], x['count']] for x in m.get('species', [])],
                                 reference_density_g_cm3=m.get('reference_density_g_cm3'))
                    if found != expected:
                        raise ValueError(f'Existing preparation differs from the arguments: {found} != {expected}')
                elif prepare_kwargs:
                    from .smiles_to_pdb import canonical_smiles
                    expected = dict(residue=prepare_kwargs['residue'], count=prepare_kwargs['count'],
                                    reference_density_g_cm3=prepare_kwargs['density'],
                                    canonical_smiles=canonical_smiles(prepare_kwargs['smiles']))
                    found = {k: m.get(k) for k in expected}
                    if found != expected:
                        raise ValueError(f'Existing preparation differs from the arguments: {found} != {expected}')
            report.section(f'{phase}: already finished, skipping')
        else:
            if phase == 'prepare' and not prepare_kwargs:
                raise ValueError('No preparation found: give --smiles, --residue and --density '
                                 '(or --dynemol-ff, --component and --density)')
            entry = dict(phase=phase, started_at=_now())
            report.section(phase, entry['started_at'])
            try:
                if phase == 'prepare' and 'components' in prepare_kwargs:
                    from .prepare_dynemol import prepare_dynemol
                    prepare_dynemol(**prepare_kwargs, output=root)
                elif phase == 'prepare':
                    prepare(**prepare_kwargs, output=root)
                elif phase == 'relax':
                    relax(root, launcher, warm_start=warm_start)
                elif phase == 'relax-internal-T':
                    relax_internal_t(root, launcher, False, internal_settings)
                else:
                    thermalize(root, launcher, False, production_check, thermal_settings)
            except BaseException as exc:
                entry.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                             error=str(exc), ended_at=_now())
                record(entry)
                report.out(f'\n=== {phase} {entry["status"]} after {_elapsed(entry)}: {exc}')
                raise
            entry.update(status='completed', ended_at=_now())
            record(entry)
            report.out(f'\n    {phase} completed in {_elapsed(entry)}')
        if phase == stop_after:
            report.out(f'\n=== stopping after {phase} as requested')
            return summarize_pipeline(root)
    return summarize_pipeline(root)


def _elapsed(entry):
    seconds = (datetime.fromisoformat(entry['ended_at'])
               - datetime.fromisoformat(entry['started_at'])).total_seconds()
    h, rest = divmod(int(round(seconds)), 3600)
    m, s = divmod(rest, 60)
    return f'{h} h {m:02d} min' if h else f'{m} min {s:02d} s' if m else f'{seconds:.1f} s'


def summarize_pipeline(root):
    """Print and return MD time per phase and the thermalization decision."""
    summary = {}
    hist = root/'relaxation/workflow_history.json'
    if hist.is_file():
        summary['relax_ps'] = sum(r.get('duration_ps', 0.) for r in json.loads(hist.read_text()))
    final = root/'relax_internal_T/final.json'
    if final.is_file():
        f = json.loads(final.read_text())
        summary.update(relax_internal_T_status=f.get('status'), relax_internal_T_cycles=f.get('cycles'),
                       relax_internal_T_ps=f.get('relax_internal_T_ps'))
    decision = root/'thermalization/final_decision.json'
    if decision.is_file():
        d = json.loads(decision.read_text())
        summary.update(thermalization_ps=d.get('final_time_ps'),
                       thermalization_action=d.get('decision', {}).get('action'),
                       thermalization_reason=d.get('decision', {}).get('reason'))
        check = d.get('production_check')
        if check:
            summary.update(production_check=check['status'], production_check_failing=check['failing'],
                           production_check_ps=d['settings']['check']['duration_ps'])
        summary['last_directory'] = d.get('last_directory')
    production = root/'production_input/production.json'
    summary['production_input'] = str(production.parent) if production.is_file() else None
    times = [summary.get(k) or 0. for k in ('relax_ps', 'relax_internal_T_ps', 'thermalization_ps',
                                            'production_check_ps')]
    summary['total_md_ps'] = sum(times)
    _print_summary(root, summary, json.loads(decision.read_text()) if decision.is_file() else None)
    return summary


def _print_summary(root, s, decision):
    f = lambda x: f'{x:g} ps'
    parts = []
    if s.get('relax_ps') is not None:
        parts.append(f'relax {f(round(s["relax_ps"], 3))}')
    if s.get('relax_internal_T_ps') is not None:
        parts.append(f'relax-internal-T {f(s["relax_internal_T_ps"])} ({s["relax_internal_T_cycles"]} cycles, '
                     f'{s["relax_internal_T_status"]})')
    if s.get('thermalization_ps') is not None:
        parts.append(f'thermalization {f(s["thermalization_ps"])}')
    if s.get('production_check_ps'):
        parts.append(f'check {f(s["production_check_ps"])}')
    rows = [('MD time', f'{f(round(s["total_md_ps"], 3))} = ' + ' + '.join(parts) if parts else '0 ps')]
    if decision:
        from .thermalization import _check_summary
        passed = s['thermalization_action'] == 'passes_screening'
        rows.append(('thermalization', f'PASS after {f(s["thermalization_ps"])}' if passed
                     else f'not passed: {s.get("thermalization_reason")}'))
        if decision.get('production_check'):
            rows.append(('production check', _check_summary(decision['production_check'])))
        rows.append(('production input', report.short(s['production_input']) if s['production_input']
                     else 'not written'))
        if s.get('last_directory'):
            rows.append(('continue from', report.short(s['last_directory'])))
    report.section('summary')
    for label, value in rows:
        report.out(f'    {label:<19}{value}')


def main():
    # Keep output in order when piped (e.g. through tee): line-buffer stdout like stderr.
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(prog='dynemol-agent', description=__doc__)
    subs = parser.add_subparsers(dest='phase', required=True)
    c = subs.add_parser('check-env', help='list the Python packages, programs and launcher found')
    c.add_argument('--launcher', default=None, help='Dynemol launcher script (default: $DYNEMOL_AGENT_LAUNCHER)')
    f = subs.add_parser('prepare-framework',
                        help='periodic covalent framework for NVT (cell from the file): fragment charges, GAFF2, Dynemol inputs')
    f.add_argument('structure', type=Path,
                   help='unit cell in one file: PDB with CRYST1, CIF, or XYZ with A/B/C vector lines')
    f.add_argument('--output', required=True, type=Path)
    f.add_argument('--supercell', type=int, nargs='+', metavar='N',
                   help='replication of the orthorhombic cell, one number per periodic axis '
                        '(default: fewest atoms for a 10-12 A cutoff)')
    f.add_argument('--seed', type=int, help='random seed for the Maxwell-Boltzmann velocities')
    f.add_argument('--recharge', type=int, default=1, metavar='N',
                   help='relax-and-recharge passes: Dynemol 0 K annealing at the fixed cell, then AM1-BCC at the '
                        'relaxed geometry; stops early when no charge changes by 0.001 e (default 1; 0: charges '
                        'at the input geometry, no Dynemol run)')
    f.add_argument('--launcher', default=None,
                   help='Dynemol launcher script for the annealing (default: $DYNEMOL_AGENT_LAUNCHER)')
    f.add_argument('--residue', default='COF')
    f.add_argument('--temperature', type=float, default=300.)
    f.add_argument('--cutoff', type=float,
                   help='A (default: largest the box allows, at most 12; replicate below 10)')
    f.add_argument('--damping-wolf', type=float, help='1/A (default: 3 / cutoff)')
    f.add_argument('--expand-cell', type=float, metavar='PERCENT',
                   help='scale the a and b cell vectors, with the atoms, by PERCENT (e.g. 1): a check whether a '
                        'layer wave comes from a cell slightly smaller than the GAFF2 lattice')
    f.add_argument('--no-cof-parameters', dest='cof_parameters', action='store_false',
                   help='do not apply the COF parameter sets (dynemol_agent/data/cof: torsions fitted to '
                        'reference data, e.g. imine C=N and N-aryl); use GAFF2/parmchk2 terms only')
    p = subs.add_parser('prepare')
    p.add_argument('--smiles', help='Mode 1: SMILES of one neutral molecule (RDKit -> GAFF2 via AmberTools)')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--residue', help='Mode 1: residue name')
    p.add_argument('--count', type=int, default=100)
    p.add_argument('--density', type=float, help='g/cm3; for Mode 2 the whole system (not with --structure)')
    p.add_argument('--temperature', type=float, default=300.)
    p.add_argument('--pressure', type=float, default=1.)
    p.add_argument('--tolerance', type=float, default=2.)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--frcmod', action='append', type=Path, default=[],
                   help='Explicit supplementary parameter file; repeat to load in order')
    p.add_argument('--formula', help='Optional explicit formula, e.g. C3H8O3')
    for phase in ('relax', 'relax-internal-T', 'thermalize'):
        q = subs.add_parser(phase)
        q.add_argument('--output', required=True, type=Path)
        q.add_argument('--launcher', default=None, help='Dynemol launcher script (default: $DYNEMOL_AGENT_LAUNCHER)')
        if phase == 'relax':
            q.add_argument('--no-warm-start', action='store_true',
                           help='let Dynemol generate stage_01 velocities')
        if phase in ('relax-internal-T', 'thermalize'):
            q.add_argument('--dry-run', action='store_true')
        if phase == 'thermalize':
            q.add_argument('--no-production-check', action='store_true',
                           help='skip the 10 ps check at production coupling')
            trial_options(q)
        if phase == 'relax-internal-T':
            q.add_argument('--cycle-ps', type=float, default=.5)
            q.add_argument('--max-cycles', type=int, default=10)
            q.add_argument('--tolerance', type=float, default=3.)
            q.add_argument('--seed', type=int, default=20261211)
    q = subs.add_parser('production-input',
                        help='(re)write RUN/production_input from a passed production check')
    q.add_argument('--output', required=True, type=Path)
    q = subs.add_parser('production-check',
                        help='repeat the 10 ps production check from the thermalized state '
                             '(production_check_NN), optionally with new electrostatics')
    q.add_argument('--output', required=True, type=Path)
    q.add_argument('--launcher', default=None, help='Dynemol launcher script (default: $DYNEMOL_AGENT_LAUNCHER)')
    q.add_argument('--cutoff', type=float, help='cutoff_radius in A for the check and production')
    q.add_argument('--damping-wolf', type=float, help='damping_Wolf in 1/A for the check and production')
    q.add_argument('--extend', type=float, default=0., metavar='PS',
                   help='first continue the thermalization by PS ps (10 ps extensions), '
                        'screen the window again, then check from the new end')
    r = subs.add_parser('run-all', help='prepare, relax, relax-internal-T and thermalize in one command')
    r.add_argument('--output', required=True, type=Path)
    r.add_argument('--launcher', default=None, help='Dynemol launcher script (default: $DYNEMOL_AGENT_LAUNCHER)')
    r.add_argument('--smiles', help='Mode 1: SMILES of one neutral molecule; required unless RUN is prepared')
    r.add_argument('--residue')
    r.add_argument('--count', type=int, default=100)
    r.add_argument('--density', type=float)
    r.add_argument('--temperature', type=float, default=300.)
    r.add_argument('--pressure', type=float, default=1.)
    r.add_argument('--packing-tolerance', type=float, default=2.)
    r.add_argument('--packing-seed', type=int, default=12345)
    r.add_argument('--frcmod', action='append', type=Path, default=[])
    r.add_argument('--formula')
    r.add_argument('--cycle-ps', type=float, default=.5)
    r.add_argument('--max-cycles', type=int, default=10)
    r.add_argument('--internal-tolerance', type=float, default=3.)
    r.add_argument('--internal-seed', type=int, default=20261211)
    r.add_argument('--skip-relax-internal-T', action='store_true')
    r.add_argument('--no-warm-start', action='store_true', help='let Dynemol generate stage_01 velocities')
    r.add_argument('--no-production-check', action='store_true',
                   help='skip the 10 ps check at production coupling')
    r.add_argument('--stop-after', choices=PHASES)
    trial_options(r)
    for q in (p, r):
        q.add_argument('--cutoff', type=float, default=DEFAULT_CUTOFF_A,
                       help=f'cutoff_radius in A (default {DEFAULT_CUTOFF_A:g}); box must exceed twice it')
        q.add_argument('--damping-wolf', type=float, default=DEFAULT_DAMPING_WOLF,
                       help=f'damping_Wolf in 1/A (default {DEFAULT_DAMPING_WOLF:g})')
        q.add_argument('--dynemol-ff', type=Path,
                       help='Mode 2: directory with input.prm and one RES.psf per component')
        q.add_argument('--component', nargs='+', action='append', metavar='RES [PDB] COUNT',
                       help='Mode 2: species, optional single-molecule PDB with PSF atom types '
                            '(without it the molecule is built from RES.psf), count; repeat')
        q.add_argument('--center', metavar='RES', help='Mode 2: component (count 1) fixed at the box centre')
        q.add_argument('--structure', type=Path, metavar='PDB',
                       help='Mode 2: complete system PDB (with CRYST1) used as the initial structure; '
                            'species, counts and box come from it, nothing is packed')
        q.add_argument('--dwff-type', choices=['diffuse', 'spc_like', 'qmmm'],
                       help="Mode 2: Dynemol's dissociative water model for the HOH component")
    for sub in subs.choices.values():
        sub.add_argument('--debug', action='store_true',
                         help='show the Python traceback for expected failures')
    a = parser.parse_args()
    try:
        _dispatch(parser, a)
    except (ValueError, RuntimeError, OSError) as exc:
        # Expected failures (checks, external programs, files): one block, no traceback.
        # Anything else is a bug and keeps its traceback.
        if a.debug:
            raise
        report_failure(exc, a.phase, sys.stderr)
        sys.exit(2)


def trial_options(q):
    q.add_argument('--extension-dt', type=float,
                   help='time step of the 10 ps extensions in fs (default 0.2)')
    q.add_argument('--extension-tau-p', type=float,
                   help='pressure relaxation time of the extensions in ps (default 0.05)')
    q.add_argument('--drift-significance', type=float,
                   help='noise-aware drift test: a drift over its limit passes if within this many '
                        'standard errors of the drift and below 3x the limit (default 2; 0 = off)')


def _mode2_kwargs(parser, a, tolerance, seed):
    """Mode 2 arguments, or None for Mode 1; rejects mixed or incomplete options."""
    if (a.dynemol_ff is None and not a.component and a.center is None and a.dwff_type is None
            and a.structure is None):
        return None
    if a.structure is not None:
        if a.dynemol_ff is None:
            parser.error('--structure needs --dynemol-ff')
        if a.density is not None:
            parser.error('--density does not apply to --structure (the box comes from its CRYST1)')
    elif a.dynemol_ff is None or not a.component or a.density is None:
        parser.error('Mode 2 needs --dynemol-ff, at least one --component and --density '
                     '(or --dynemol-ff and --structure)')
    if a.smiles is not None or a.residue is not None or a.frcmod or a.formula:
        parser.error('--smiles/--residue/--frcmod/--formula belong to Mode 1, not --dynemol-ff')
    components = []
    for values in a.component or []:
        if len(values) not in (2, 3):
            parser.error(f'--component {" ".join(values)}: give RES COUNT or RES PDB COUNT')
        res, count = values[0], values[-1]
        try:
            components.append((res, Path(values[1]) if len(values) == 3 else None, int(count)))
        except ValueError:
            parser.error(f'--component {res}: COUNT must be an integer')
    return dict(components=components, forcefield_dir=a.dynemol_ff, density=a.density,
                center=a.center, temperature=a.temperature, pressure=a.pressure,
                tolerance=tolerance, seed=seed, cutoff=a.cutoff, damping=a.damping_wolf,
                dwff_type=a.dwff_type, structure=a.structure)


def _dispatch(parser, a):
    if a.phase == 'prepare-framework':
        from .framework_prepare import prepare_framework
        prepare_framework(a.structure, a.output, supercell=a.supercell, seed=a.seed,
                          residue=a.residue, temperature=a.temperature, cutoff=a.cutoff,
                          damping=a.damping_wolf, recharge=a.recharge, launcher=a.launcher,
                          cof_parameters=a.cof_parameters, expand_cell=a.expand_cell)
        return
    if a.phase == 'check-env':
        from .check_env import check_environment
        sys.exit(1 if check_environment(a.launcher) else 0)
    if a.phase == 'run-all':
        from .relax_internal_T import InternalTSettings
        try:
            formula = parse_formula(a.formula)
        except ValueError as exc:
            parser.error(str(exc))
        kwargs = _mode2_kwargs(parser, a, a.packing_tolerance, a.packing_seed)
        given = [a.smiles, a.residue, a.density]
        if kwargs is None and any(v is not None for v in given) and not all(v is not None for v in given):
            parser.error('--smiles, --residue and --density go together')
        if kwargs is None and a.smiles is not None:
            kwargs = dict(
                smiles=a.smiles, residue=a.residue, count=a.count, density=a.density,
                temperature=a.temperature, pressure=a.pressure, tolerance=a.packing_tolerance,
                seed=a.packing_seed, expected_formula=formula, frcmods=a.frcmod,
                cutoff=a.cutoff, damping=a.damping_wolf)
        run_all(a.output, launcher=a.launcher, prepare_kwargs=kwargs,
                internal_settings=InternalTSettings(a.temperature, a.cycle_ps, a.max_cycles,
                                                    a.internal_tolerance, a.internal_seed),
                skip_internal_T=a.skip_relax_internal_T, stop_after=a.stop_after,
                warm_start=not a.no_warm_start, production_check=not a.no_production_check,
                thermal_settings=thermalization_settings(not a.no_production_check, a.extension_dt,
                                                         a.extension_tau_p, a.drift_significance))
    elif a.phase == 'prepare':
        kwargs = _mode2_kwargs(parser, a, a.tolerance, a.seed)
        if kwargs is not None:
            from .prepare_dynemol import prepare_dynemol
            prepare_dynemol(**kwargs, output=a.output)
            return
        if a.smiles is None or a.residue is None or a.density is None:
            parser.error('Mode 1 needs --smiles, --residue and --density '
                         '(or use --dynemol-ff with --component or --structure)')
        try:
            formula = parse_formula(a.formula)
        except ValueError as exc:
            parser.error(str(exc))
        prepare(a.smiles, a.output, residue=a.residue, count=a.count,
                density=a.density, temperature=a.temperature, pressure=a.pressure,
                tolerance=a.tolerance, seed=a.seed, expected_formula=formula, frcmods=a.frcmod,
                cutoff=a.cutoff, damping=a.damping_wolf)
    elif a.phase == 'production-input':
        from .production_input import write_production_input
        write_production_input(a.output.resolve(strict=True))
    elif a.phase in ('relax-internal-T', 'production-check') and is_framework(a.output):
        parser.error(f'{a.phase} does not apply to a prepare-framework run (atomic thermostat, NVT); '
                     'use run-all or thermalize')
    elif a.phase == 'production-check':
        from .thermalization import run_production_check
        from .production_input import write_production_input
        root = a.output.resolve(strict=True)
        result = run_production_check(root/'thermalization', launcher=a.launcher,
                                      updates=dict(cutoff_radius=a.cutoff, damping_Wolf=a.damping_wolf),
                                      extend_ps=a.extend)
        if result['production_check']['status'] == 'passes_screening':
            _hand_off(root, write_production_input)
    elif a.phase in ('relax', 'thermalize') and is_framework(a.output):
        from . import framework_thermalize as ft
        from .dynemol import resolve_launcher
        from .production_input import write_production_input
        root = a.output.resolve(strict=True)
        if a.phase == 'relax':
            ft.relax(root, resolve_launcher(a.launcher))
        elif a.dry_run:
            parser.error('--dry-run is not available for frameworks')
        else:
            ft.thermalize(root, resolve_launcher(a.launcher),
                          ft.SolidSettings(run_check=not a.no_production_check))
            _hand_off(root, write_production_input)
    elif a.phase == 'relax':
        relax(a.output.resolve(strict=True), a.launcher, warm_start=not a.no_warm_start)
    elif a.phase == 'relax-internal-T':
        from .relax_internal_T import InternalTSettings
        root = a.output.resolve(strict=True)
        settings = InternalTSettings(float(load_preparation(root)['temperature_K']), a.cycle_ps,
                                  a.max_cycles, a.tolerance, a.seed)
        relax_internal_t(root, a.launcher, a.dry_run, settings)
    else:
        thermalize(a.output.resolve(strict=True), a.launcher, a.dry_run, not a.no_production_check,
                   thermalization_settings(not a.no_production_check, a.extension_dt,
                                           a.extension_tau_p, a.drift_significance))


if __name__ == '__main__':
    main()
