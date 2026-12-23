"""Conservative preflight checks for fresh classical Dynemol MD (PDB)."""
from dataclasses import dataclass, field
from pathlib import Path
import math
import re


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dt_fs: float | None = None

    @property
    def ok(self):
        return not self.errors


def _real(value):
    number = float(value.lower().replace('d', 'e'))
    if not math.isfinite(number):
        raise ValueError('nonfinite value')
    return number


def validate_card(card, structure=None, velocities=None, *, system_kind=None):
    """Validate a fresh MM_Dynamics input, optionally with its structure.

    system_kind='isolated' explicitly forbids PBC; 'periodic' and 'framework'
    require it ('framework': a periodic covalent solid, one molecule by design,
    so the one-molecule-with-PBC warning is not given). No molecular-count
    heuristic is used as an error. With structure omitted, file checks are incomplete.
    Does not modify inputs or launch Dynemol.
    """
    result = ValidationResult()
    error, warn = result.errors.append, result.warnings.append
    card = Path(card)
    if system_kind not in (None, 'isolated', 'periodic', 'framework'):
        raise ValueError('system_kind must be isolated, periodic, framework or None')
    values = {}
    for n, line in enumerate(card.read_text().splitlines(), 1):
        active = line.split('!', 1)[0].strip()
        if not active or '=' not in active:
            continue
        key, value = active.split('=', 1)
        key = re.sub(r'\s+', '', key).casefold()
        if key in values:
            error(f'Duplicate assignment: {key} (line {n})')
        values[key] = value.strip()

    def number(key, default=None, *, integer=False, positive=False):
        raw = values.get(key, default)
        try:
            val = int(raw) if integer else _real(str(raw))
            if positive and val <= 0:
                raise ValueError()
            return val
        except (ValueError, TypeError):
            error(f'Invalid or missing {key}: {raw!r}')
            return None

    if values.get('driver') != 'MM_Dynamics' or values.get('driver_mm', 'MM_Dynamics') != 'MM_Dynamics':
        error('Only classical MM_Dynamics is supported by this validator.')
        return result
    if values.get('file_type') != 'structure' or values.get('file_format') != 'pdb':
        error('Only file_type = structure and file_format = pdb are supported.')
        return result
    start = number('t_i', '0')
    end = number('t_f')
    steps = number('n_t', integer=True, positive=True)
    if start is not None and end is not None:
        if end <= start:
            error('t_f must exceed t_i.')
        elif steps:
            dt = (end-start)/steps
            if not math.isfinite(dt) or dt <= 0:
                error('Invalid integration time step.')
            else:
                result.dt_fs = dt*1000
                if result.dt_fs > 1:
                    warn('Time step > 1 fs: verify integrator and force field compatibility.')

    pbc = None
    match = re.fullmatch(r'\[\s*([01])\s*,\s*([01])\s*,\s*([01])\s*\]', values.get('pbc', ''))
    if match:
        pbc = tuple(map(int, match.groups()))
    else:
        error('Specify PBC explicitly as [ 0 , 0 , 0 ] or a valid 0/1 combination.')
    if pbc is not None:
        if system_kind == 'isolated' and any(pbc):
            error('An explicitly isolated system must not use PBC.')
        if system_kind in ('periodic', 'framework') and not any(pbc):
            error('A periodic system requires PBC.')
    pressure_on = 'pressure_relaxation_time' in values
    if pressure_on:
        number('pressure_relaxation_time', positive=True)
        number('pressure', '1')  # Negative pressure can be intentional.
        if pbc is not None:
            if not any(pbc):
                error('Barostat requires periodic boundaries for this MD workflow.')
            elif not all(pbc):
                warn('Barostat with partial PBC: verify pressure coupling geometry.')
    thermostat = values.get('thermostat', 'Microcanonical')
    if thermostat not in ('Microcanonical', 'Berendsen', 'Nose_Hoover', 'NH_Reversible'):
        error(f'Unrecognized thermostat: {thermostat}')
    if thermostat != 'Microcanonical':
        temp = number('temperature', '300')
        if temp is not None and temp < 0:
            error('Bath temperature must be nonnegative.')
        number('thermal_relaxation_time', '0.25', positive=True)
    for key in ('thermal_relaxation_time', 'pressure_relaxation_time'):
        if key in values and result.dt_fs is not None:
            try:
                if 0 < _real(values[key])*1000 < result.dt_fs:
                    warn(f'{key} is shorter than the integration time step; verify quenching protocol.')
            except ValueError:
                pass
    cutoff = number('cutoff_radius', '50', positive=True)
    damping = number('damping_wolf', '0.001')
    if damping is not None and damping < 0:
        error('damping_Wolf must be nonnegative.')

    ns = number('n_of_species', '1', integer=True, positive=True)
    nm = number('n_of_molecules', integer=True, positive=True)
    expected = []
    if ns:
        for i in range(1, ns+1):
            prefix = f'species({i})%'
            residue = values.get(prefix+'residue', '')
            count = number(prefix+'n_of_molecules', integer=True, positive=True)
            atoms = number(prefix+'n_of_atoms', integer=True, positive=True)
            if len(residue) != 3:
                error(f'Invalid residue name for species {i}: {residue!r}')
            if count and atoms and len(residue)==3:
                expected.append((residue, count, atoms))
        if any(int(m.group(1)) not in range(1, ns+1) for k in values if (m:=re.match(r'species\((\d+)\)%', k))):
            error('Species index outside declared N_of_species.')
    if ns and len(expected)==ns and nm is not None and sum(x[1] for x in expected)!=nm:
        error('N_of_molecules disagrees with sum of species counts.')
    if nm==1 and pbc and any(pbc) and system_kind != 'framework':
        warn('One molecule with PBC: verify intended periodic representation (e.g. crystal).')

    groups = []
    box = None
    total_atoms = None
    if structure is None:
        warn('Structure not supplied: cell and molecular composition checks skipped.')
    else:
        structure = Path(structure)
        if not structure.is_file():
            error(f'Missing structure: {structure}')
        else:
            current = None
            seen = set()
            master = False
            for n, line in enumerate(structure.read_text().splitlines(),1):
                if line.startswith('MASTER'):
                    master=True
                    break
                if line.startswith('CRYST1'):
                    try:
                        # Dynemol fixed columns: 10-15, 19-24, 28-33.
                        box = tuple(_real(line[a:b].strip()) for a,b in ((9,15),(18,24),(27,33)))
                        if any(x<=0 for x in box):
                            raise ValueError()
                    except ValueError:
                        error('Invalid CRYST1 cell lengths in Dynemol columns.')
                        box=None
                if line[:6].strip() not in ("ATOM", "HETATM"):
                    continue
                try:
                    residue=line[17:20].strip()
                    resid=int(line[22:29])
                    for a,b in ((30,38),(38,46),(46,54)):
                        _real(line[a:b].strip())
                except ValueError:
                    error(f'Invalid ATOM record at line {n}.')
                    continue
                key=(residue,resid)
                if key!=current:
                    if key in seen:
                        error(f'Noncontiguous residue {key}; regroup structure first.')
                    seen.add(key)
                    groups.append([residue,1])
                    current=key
                else:
                    groups[-1][1]+=1
            if not master:
                error('Missing MASTER record in Dynemol PDB.')
            total_atoms=sum(g[1] for g in groups)
            if not groups:
                error('No ATOM records found.')
            if ns and len(expected)==ns:
                wanted=[(r,a) for r,c,a in expected for _ in range(c)]
                if [tuple(g) for g in groups]!=wanted:
                    error(f'PDB composition/order differs from card: expected {len(wanted)} molecules/{sum(a for _,a in wanted)} atoms; found {len(groups)} molecules/{total_atoms} atoms.')
            if pbc and any(pbc):
                if box is None:
                    error('Periodic simulation requires a valid CRYST1 cell.')
                elif cutoff is not None and cutoff > min(l/2 for l,p in zip(box,pbc) if p):
                    warn('Cutoff exceeds half the shortest periodic cell length; verify image/cutoff treatment.')
    logical=values.get('read_velocities','false').casefold()
    if logical not in ('t','true','.true.','t_','f','false','.false.','f_'):
        error(f'Unrecognized read_velocities value: {logical}')
    elif logical in ('t','true','.true.','t_'):
        path=Path(velocities) if velocities is not None else card.parent/'velocity_MM.inpt'
        if not path.is_file():
            error(f'read_velocities=true but missing {path}')
        else:
            try:
                rows=[line.split() for line in path.read_text().splitlines() if line.strip()]
                if not rows or any(len(row)!=3 for row in rows):
                    raise ValueError()
                for row in rows:
                    for x in row:
                        _real(x)
                if total_atoms is not None and len(rows)!=total_atoms:
                    error(f'Velocity count {len(rows)} differs from atom count {total_atoms}.')
            except ValueError:
                error('Expected three finite velocity components per nonblank line.')
    elif velocities is not None:
        warn('Velocity file supplied but read_velocities=false.')
    return result
