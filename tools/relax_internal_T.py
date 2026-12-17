"""Internal-T relaxation (relax-internal-T): remove excess intramolecular kinetic energy after relaxation.

With a molecular (centre-of-mass) Berendsen thermostat, energy stored in
intramolecular motion leaves only through intra-to-intermolecular transfer
(about 50-70 ps in Tests 40/41). This stage instead resets the motion of every
atom relative to its molecular centre of mass to a Maxwell-Boltzmann draw at
the bath temperature, keeps each molecular centre-of-mass velocity, and runs a
short continuation segment. The kinetic half of the excess is removed at each
reassignment; the potential half returns to kinetic form within a few
vibrational periods, so the excess roughly halves per cycle.

Only the input velocities of each cycle are changed. Coordinates continue from
the binary checkpoint (sandbox.trunk/coords.inpt); card, force field and
thermostat/barostat settings are inherited from the source run unchanged.
Per-cycle metadata is written to sandbox.trunk/.

Velocity file: one atom per line, three components, m/s, input.pdb order.
Masses: g/mol from the NATOM section of each species' PSF.

Thermal groups follow Dynemol's molecular thermostat: an ordinary molecule is one group
(its centre of mass); every atom of a dissociative-water (DWFF, residue HOH) molecule is
a group of its own, so it has no internal motion to reset.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import math
import shutil

import numpy as np

from .continuation import _read_card, _real, prepare_continuation
from .dynemol import COORDS_INPUT, COORDS_OUTPUT, requires_coordinate_restart, run
from .run_validation import check_run
from .analysis import summarize_stage
from .thermal import read_thermal_metadata
from .card_validation import validate_card
from .workflow_history import save_history, update_stage, timestamp
from .prepare_dynemol import DWFF_RESIDUE

# Dynemol constants (constants_m.f): boltz [J/K], imol [kg per g/mol].
BOLTZ = 1.3806488e-23
IMOL = 0.166053906e-26
RESET_METADATA = Path('sandbox.trunk/relax_internal_T.json')
SOURCE_VELOCITIES = Path('sandbox.trunk/velocity_MM.source')


@dataclass(frozen=True)
class InternalTSettings:
    temperature_K: float = 300.
    cycle_ps: float = 0.5
    max_cycles: int = 10
    # 3 K: a residual internal deficit/excess appears as drift in the 20 ps thermalization
    # pilot (5 K limit); Test 43 stopped at 291.9 K with 10 K and needed an extra segment.
    tolerance_K: float = 3.
    seed: int = 20261211

    def __post_init__(self):
        if (not all(math.isfinite(v) and v > 0 for v in
                    (self.temperature_K, self.cycle_ps, self.tolerance_K))
                or isinstance(self.max_cycles, bool) or not isinstance(self.max_cycles, int)
                or not 1 <= self.max_cycles <= 50
                or isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0):
            raise ValueError('Invalid internal-T relaxation settings')


@dataclass(frozen=True)
class Topology:
    masses: np.ndarray        # g/mol, input.pdb order
    group: np.ndarray         # thermal-group index of each atom
    n_groups: int             # molecules, with each DWFF atom counted as a group
    n_molecules: int          # molecules (residues), as Dynemol's active_molecules

    @property
    def internal_dof(self):
        return 3*len(self.masses) - 3*self.n_groups


# ---------------------------------------------------------------- topology

def read_psf_masses(path):
    """Masses (g/mol) from the NATOM section; column 8 in CHARMM/NAMD and exported PSFs."""
    lines = Path(path).read_text().splitlines()
    heads = [i for i, s in enumerate(lines) if '!NATOM' in s]
    if len(heads) != 1:
        raise ValueError(f'{path}: expected one !NATOM section')
    n = int(lines[heads[0]].split()[0])
    rows = lines[heads[0]+1:heads[0]+1+n]
    if n <= 0 or len(rows) != n:
        raise ValueError(f'{path}: truncated NATOM section')
    masses = []
    for row in rows:
        fields = row.split()
        if len(fields) < 8:
            raise ValueError(f'{path}: short atom record: {row!r}')
        m = _real(fields[7])
        if m <= 0:
            raise ValueError(f'{path}: nonpositive mass')
        masses.append(m)
    return np.array(masses)


def _pdb_atoms(path):
    atoms = []
    with Path(path).open() as stream:
        for line in stream:
            record = line[:6].strip()
            if record in ('MASTER', 'END'):
                break
            if record in ('ATOM', 'HETATM'):
                atoms.append((line[17:20].strip(), line[21:22].strip(), line[22:29].strip()))
    return atoms


def read_topology(workdir, psf_dir=None):
    """Map atoms to molecules from card species blocks, PSF masses and input.pdb.

    PSFs are read from `psf_dir` (default: `workdir`).
    """
    root = Path(workdir)
    psf_root = Path(psf_dir) if psf_dir is not None else root
    card = _read_card(root/'card.inpt')
    n_species = int(card.get('n_of_species', '1'))
    atoms = _pdb_atoms(root/'input.pdb')
    masses, group = [], []
    cursor = mol = groups = 0
    for s in range(1, n_species+1):
        key = f'species({s})%'
        residue = card[key+'residue'].strip()
        count = int(card[key+'n_of_molecules'])
        flex = card.get(key+'flex', 'true').strip().casefold()
        if flex not in ('t', 'true', '.true.', 't_'):
            raise ValueError(f'{residue}: rigid species are not supported by internal-T relaxation')
        m = read_psf_masses(psf_root/f'{residue}.psf')
        declared = card.get(key+'n_of_atoms')
        if declared is not None and int(declared) != len(m):
            raise ValueError(f'{residue}: card N_of_atoms {declared} != PSF {len(m)}')
        for _ in range(count):
            block = atoms[cursor:cursor+len(m)]
            if len(block) != len(m) or {a[0] for a in block} != {residue}:
                raise ValueError(f'input.pdb does not match species {residue} at atom {cursor+1}')
            if len({a[1:] for a in block}) != 1:
                raise ValueError(f'Molecule {mol+1}: atoms do not share one residue number')
            masses.extend(m)
            if residue == DWFF_RESIDUE:          # DWFF: every atom is a thermal group
                group.extend(range(groups, groups+len(m))); groups += len(m)
            else:
                group.extend([groups]*len(m)); groups += 1
            cursor += len(m); mol += 1
    if cursor != len(atoms):
        raise ValueError(f'Card species cover {cursor} atoms; input.pdb has {len(atoms)}')
    return Topology(np.array(masses), np.array(group), groups, mol)


# ---------------------------------------------------------------- velocities

def read_velocities(path, n_atoms):
    v = np.array([[_real(x) for x in line.split()]
                  for line in Path(path).read_text().splitlines() if line.strip()])
    if v.shape != (n_atoms, 3) or not np.isfinite(v).all():
        raise ValueError(f'{path}: expected {n_atoms} rows of three finite velocities')
    return v


def write_velocities(path, v):
    """List-directed layout readable by Dynemol (read(33,*)); written atomically."""
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(''.join(f'{a:25.15E}{b:25.15E}{c:25.15E}\n' for a, b, c in v))
    temp.replace(path)


def _com_velocities(v, top):
    """Centre-of-mass velocity and mass of every thermal group."""
    kg = top.masses*IMOL
    M = np.bincount(top.group, weights=kg, minlength=top.n_groups)
    P = np.stack([np.bincount(top.group, weights=kg*v[:, k], minlength=top.n_groups)
                  for k in range(3)], axis=1)
    return P/M[:, None], M


def temperatures(v, top):
    """Molecular-thermostat convention: f_com = 3G, f_internal = 3N - 3G (G thermal groups).

    internal_K is None when there is no internal motion (every group a single atom).
    """
    kg = top.masses*IMOL
    vcm, M = _com_velocities(v, top)
    e_total = 0.5*np.sum(kg[:, None]*v*v)
    e_com = 0.5*np.sum(M[:, None]*vcm*vcm)
    n, g = len(kg), top.n_groups
    return dict(com_K=2*e_com/(3*g*BOLTZ),
                internal_K=(2*(e_total-e_com)/(top.internal_dof*BOLTZ) if top.internal_dof else None),
                atomic_K=2*e_total/(3*n*BOLTZ))


def warm_start(top, temperature_K, rng):
    """Initial velocities with both COM and internal motion at temperature_K.

    Atomic Maxwell-Boltzmann draw, split into thermal-group COM and relative parts; the
    COM part has the total momentum removed and is scaled to (3G-3) kB T / 2, the relative
    part (per-group momentum removed) to (3N-3G) kB T / 2 (absent when every group is an atom).
    """
    kg = top.masses*IMOL
    u = rng.standard_normal((len(kg), 3))*np.sqrt(BOLTZ*temperature_K/kg)[:, None]
    vcm, M = _com_velocities(u, top)
    vcm -= (M[:, None]*vcm).sum(axis=0)/M.sum()
    vcm *= math.sqrt(0.5*(3*top.n_groups-3)*BOLTZ*temperature_K/(0.5*np.sum(M[:, None]*vcm*vcm)))
    rel = u - _com_velocities(u, top)[0][top.group]
    if top.internal_dof:
        rel *= math.sqrt(0.5*top.internal_dof*BOLTZ*temperature_K/(0.5*np.sum(kg[:, None]*rel*rel)))
    return vcm[top.group] + rel


def write_warm_start(root, output_dir, temperature_K, seed):
    """Write warm-start velocities for a prepared run (input.pdb, card.inpt, forcefield/)."""
    root, out = Path(root), Path(output_dir)
    top = read_topology(root, root/'forcefield')
    out.mkdir(parents=True, exist_ok=False)
    v = warm_start(top, temperature_K, np.random.default_rng(seed))
    path = out/'velocity_MM.inpt'
    write_velocities(path, v)
    t = temperatures(v, top)
    report = dict(version=1, method='warm_start_maxwell_boltzmann', temperature_K=temperature_K,
                  seed=seed, temperatures_K=t, atoms=len(top.masses), molecules=top.n_molecules,
                  thermal_groups=top.n_groups,
                  total_momentum_g_mol_m_s=(top.masses[:, None]*v).sum(axis=0).tolist(),
                  sha256=_sha256(path), created_at=timestamp())
    (out/'warm_start.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return path, report


def reassign(v, top, temperature_K, rng):
    """Keep thermal-group COM velocities; redraw relative motion at temperature_K exactly.

    The Gaussian draw has its per-group momentum removed, then is scaled so the total
    internal kinetic energy equals (3N-3G) kB T / 2. Total momentum is unchanged; atoms
    that are groups of their own (DWFF) keep their velocities.
    """
    kg = top.masses*IMOL
    vcm, _ = _com_velocities(v, top)
    if not top.internal_dof:
        raise ValueError('No internal motion to reassign: every thermal group is a single atom')
    u = rng.standard_normal(v.shape)*np.sqrt(BOLTZ*temperature_K/kg)[:, None]
    ucm, _ = _com_velocities(u, top)
    u -= ucm[top.group]
    target = 0.5*top.internal_dof*BOLTZ*temperature_K
    u *= math.sqrt(target/(0.5*np.sum(kg[:, None]*u*u)))
    return vcm[top.group] + u


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_internal_reset(workdir, top, settings, cycle):
    """Rewrite a prepared cycle's velocity_MM.inpt; record provenance in sandbox.trunk."""
    root = Path(workdir)
    sandbox = root/'sandbox.trunk'
    if not (root/COORDS_INPUT).is_file():
        raise ValueError('Internal-T relaxation requires a binary coordinate continuation (sandbox.trunk/coords.inpt)')
    for name in (RESET_METADATA, SOURCE_VELOCITIES):
        if (root/name).exists():
            raise FileExistsError(root/name)
    path = root/'velocity_MM.inpt'
    shutil.copy2(path, root/SOURCE_VELOCITIES)
    v = read_velocities(path, len(top.masses))
    before = temperatures(v, top)
    rng = np.random.default_rng([settings.seed, cycle])
    new = reassign(v, top, settings.temperature_K, rng)
    after = temperatures(new, top)
    write_velocities(path, new)
    check = validate_card(root/'card.inpt', root/'input.pdb', path, system_kind='periodic')
    if not check.ok:
        raise ValueError('Velocity validation failed: ' + '; '.join(check.errors))
    p_before = (top.masses[:, None]*v).sum(axis=0)
    p_after = (top.masses[:, None]*new).sum(axis=0)
    report = dict(version=1, cycle=cycle, method='internal_velocity_reassignment',
                  settings=asdict(settings), rng=[settings.seed, cycle],
                  temperatures_before_K=before, temperatures_after_K=after,
                  max_com_velocity_change_m_s=float(np.max(np.abs(
                      _com_velocities(new, top)[0]-_com_velocities(v, top)[0]))),
                  total_momentum_change_g_mol_m_s=(p_after-p_before).tolist(),
                  source_velocities=str(SOURCE_VELOCITIES), source_sha256=_sha256(root/SOURCE_VELOCITIES),
                  reassigned_sha256=_sha256(path), created_at=timestamp())
    (root/RESET_METADATA).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


# ---------------------------------------------------------------- workflow

def _cycle_steps(source, cycle_ps):
    card = _read_card(source/'card.inpt')
    dt = 1000*(_real(card['t_f'])-_real(card.get('t_i', '0')))/int(card['n_t'])
    steps = round(1000*cycle_ps/dt)
    log, frame = int(card['mm_log_step']), int(card['mm_frame_step'])
    if (steps <= 0 or not math.isclose(steps*dt, 1000*cycle_ps, rel_tol=0, abs_tol=1e-7)
            or steps % log or steps % frame or steps//log < 10):
        raise ValueError(f'Cycle {cycle_ps} ps is not a whole number of steps compatible with '
                         f'dt={dt:g} fs, MM_log_step={log}, MM_frame_step={frame} (>=10 log samples)')
    return steps, dt


def _check_source(source, forcefield_names):
    checked = check_run(source)
    if not checked.ok:
        raise RuntimeError('Source validation: ' + '; '.join(checked.errors))
    if not requires_coordinate_restart(source) or not (source/COORDS_OUTPUT).is_file():
        raise ValueError('Source must be an agent run with a binary endpoint (sandbox.trunk/coords.out)')
    meta = read_thermal_metadata(source)
    if meta is None or meta.thermostat_type != 'molecular':
        raise ValueError('Internal-T relaxation applies to molecular-thermostat runs; '
                         'an atomic thermostat already acts on internal motion')
    top = read_topology(source)
    n = len(top.masses)
    if (meta.active_atoms != n or meta.atomic_dof != 3*n
            or meta.active_molecules != top.n_molecules or meta.temperature_dof != 3*top.n_groups
            or meta.groups != top.n_groups):
        raise ValueError('Thermal metadata does not describe a fully flexible system matching the topology '
                         f'(Dynemol: {meta.groups} thermal groups, {meta.temperature_dof} dof; '
                         f'agent: {top.n_groups} groups, {top.n_molecules} molecules)')
    for name in forcefield_names:
        if Path(name).name != name or not (source/name).is_file():
            raise FileNotFoundError(source/name)
    return top


def _tail_internal(analysis):
    stats = analysis.get('series', {}).get('nuclear', {}).get('statistics', {})
    value = stats.get('temperature_internal_K', {}).get('mean')
    if value is None or not math.isfinite(value):
        raise ValueError('Internal temperature unavailable from cycle analysis')
    return float(value)


def run_relax_internal_T(source, output, forcefield_names, *, launcher=None,
               settings=InternalTSettings(), dry_run=False):
    """Run reassignment cycles from `source` into `output`; stop within tolerance.

    Returns a dict with status 'converged', 'max_cycles' or 'not_required' and the
    endpoint directory to continue from.
    """
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if output.exists() or source in output.parents:
        raise ValueError('Choose a new relax-internal-T directory outside the source run')
    names = tuple(forcefield_names)
    meta = read_thermal_metadata(source)
    if meta is not None and meta.thermostat_type == 'atomic':
        # The atomic thermostat acts on every atom, so there is no separate internal
        # temperature to reset (e.g. Dynemol's dissociative water forces it).
        final = dict(source=str(source), status='not_required', cycles=0, relax_internal_T_ps=0.,
                     reason='atomic thermostat: internal motion is thermostatted directly',
                     last_directory=str(source), completed_at=timestamp())
        if not dry_run:
            output.mkdir(parents=True)
            (output/'final.json').write_text(json.dumps(final, indent=2)+'\n')
        print('Internal-T relaxation: not required (atomic thermostat acts on internal motion). '
              f'Continue from {source}', flush=True)
        return final
    top = _check_source(source, names)
    steps, dt = _cycle_steps(source, settings.cycle_ps)
    endpoint = temperatures(read_velocities(source/'velocity_MM.out', len(top.masses)), top)
    print(f'Source endpoint: T_com = {endpoint["com_K"]:.1f} K, '
          f'T_internal = {endpoint["internal_K"]:.1f} K (instantaneous)', flush=True)
    config = dict(source=str(source), settings=asdict(settings), cycle_steps=steps, dt_fs=dt,
                  forcefield_names=list(names), source_endpoint_K=endpoint,
                  atoms=len(top.masses), molecules=top.n_molecules, thermal_groups=top.n_groups)
    if dry_run:
        with TemporaryDirectory(prefix='dynemol-relax-internal-T-preflight-') as tmp:
            path = Path(tmp)/'cycle_01'
            prep = prepare_continuation(source, path, [source/f for f in names],
                                        duration_ps=settings.cycle_ps, steps=steps,
                                        system_kind='periodic')
            if not prep.ok:
                raise RuntimeError('; '.join(prep.errors))
            report = apply_internal_reset(path, top, settings, 1)
        print(f'Internal-T relaxation preparation: PASS (no MD). Cycle 1 would set T_internal '
              f'{report["temperatures_before_K"]["internal_K"]:.1f} -> '
              f'{report["temperatures_after_K"]["internal_K"]:.1f} K; '
              f'{settings.cycle_ps:g} ps per cycle ({steps:,} steps), up to {settings.max_cycles} cycles.', flush=True)
        return dict(config, status='dry_run', preview=report)

    output.mkdir(parents=True)
    history = []
    save_history(output, history)
    previous, elapsed, status = source, 0., 'max_cycles'
    if abs(endpoint['internal_K']-settings.temperature_K) <= settings.tolerance_K:
        status = 'not_required'
    for cycle in range(1, settings.max_cycles+1):
        if status == 'not_required':
            break
        name = f'cycle_{cycle:02d}'
        path = output/name
        record = dict(stage=name, relative_directory=name, directory=str(path), status='preparing',
                      start_time_ps=elapsed, duration_ps=settings.cycle_ps, steps=steps, dt_fs=dt,
                      previous_directory=str(previous), started_at=timestamp())
        history.append(record); save_history(output, history)
        try:
            prep = prepare_continuation(previous, path, [previous/f for f in names],
                                        duration_ps=settings.cycle_ps, steps=steps,
                                        system_kind='periodic')
            record['preparation_warnings'] = list(prep.warnings)
            if not prep.ok:
                raise RuntimeError('; '.join(prep.errors))
            record['internal_reset'] = apply_internal_reset(path, top, settings, cycle)
            record['effective_card'] = (path/'card.inpt').read_text()
            update_stage(output, history, record, status='running')
            run(path, launcher=launcher)
            update_stage(output, history, record, status='validating')
            checked = check_run(path)
            record['execution_warnings'] = list(checked.warnings)
            record['execution_errors'] = list(checked.errors)
            if not checked.ok:
                raise RuntimeError('; '.join(checked.errors))
            elapsed += settings.cycle_ps
            update_stage(output, history, record, status='analyzing', simulation_validated=True,
                         cumulative_time_ps=elapsed)
            analysis = summarize_stage(path, dt, system_kind='periodic')
            t_int = _tail_internal(analysis)
            update_stage(output, history, record, status='completed', analysis=analysis,
                         internal_temperature_tail_K=t_int, completed_at=timestamp())
            print(f'{name}: T_internal {record["internal_reset"]["temperatures_before_K"]["internal_K"]:.1f} K '
                  f'-> reassigned {settings.temperature_K:g} K -> tail mean {t_int:.1f} K', flush=True)
            previous = path
            if abs(t_int-settings.temperature_K) <= settings.tolerance_K:
                status = 'converged'
                break
        except (Exception, KeyboardInterrupt) as exc:
            update_stage(output, history, record,
                         status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         failed_phase=record['status'], error=str(exc), ended_at=timestamp())
            raise
    final = dict(config, status=status, cycles=len(history), relax_internal_T_ps=elapsed,
                 last_directory=str(previous), completed_at=timestamp())
    (output/'final.json').write_text(json.dumps(final, indent=2, allow_nan=False)+'\n')
    print(f'Internal-T relaxation: {status} after {len(history)} cycle(s), {elapsed:g} ps. '
          f'Continue from {previous}', flush=True)
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, type=Path, help='Completed agent run (binary endpoint)')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--forcefield', nargs='+', required=True)
    p.add_argument('--launcher', default=None, help='Dynemol launcher script (default: $DYNEMOL_AGENT_LAUNCHER)')
    p.add_argument('--temperature', type=float, default=300.)
    p.add_argument('--cycle-ps', type=float, default=.5)
    p.add_argument('--max-cycles', type=int, default=10)
    p.add_argument('--tolerance', type=float, default=3.)
    p.add_argument('--seed', type=int, default=20261211)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    run_relax_internal_T(a.source, a.output, a.forcefield, launcher=a.launcher, dry_run=a.dry_run,
               settings=InternalTSettings(a.temperature, a.cycle_ps, a.max_cycles, a.tolerance, a.seed))


if __name__ == '__main__':
    main()
