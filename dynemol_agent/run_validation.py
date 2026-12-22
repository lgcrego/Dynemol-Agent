"""Post-run checks for fresh classical Dynemol MD segments.

Checks saved output, not equilibrium, exact restart fidelity or process status.
"""
from dataclasses import dataclass, field
from pathlib import Path
import math
import re

from .continuation import read_final_frame, _read_card, _identity, _real
from .analysis import read_series, NUCLEAR, THERMO, _nvt
from .dynemol import (COORDS_OUTPUT, AGENT_METADATA, inspect_coordinate_restart,
                      requires_coordinate_restart, agent_input_mode)


@dataclass
class RunResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    expected_steps: int | None = None
    last_step: int | None = None
    final_time_ps: float | None = None

    @property
    def ok(self):
        return not self.errors


_BAD_NUMBER = re.compile(r'(?<![\w.])[+-]?(?:nan(?:\([^)]*\))?|inf(?:inity)?)(?![\w.])', re.I)
_ABORT = re.compile(r'\b(?:halting|execution\s+(?:halted|aborted)|error\s+stop|forrtl:\s*severe|segmentation fault|fatal error)\b', re.I)


def _scan_log(path, *, console=False):
    """Scan diagnostics; collect step IDs from the five-column console rows."""
    steps = []
    energy_record = False
    with path.open() as stream:
        for lineno, line in enumerate(stream, 1):
            if _BAD_NUMBER.search(line) or _ABORT.search(line):
                raise ValueError(f'{path.name}:{lineno}: {line.strip()}')
            fields = line.split()
            if console and len(fields) == 5 and re.fullmatch(r'\d+', fields[0]):
                step = int(fields[0])
                try:
                    nums = [_real(x) for x in fields[1:]]
                except ValueError as exc:
                    raise ValueError(f'Invalid numerical row in {path.name}:{lineno}') from exc
                if nums[0] < 0:
                    raise ValueError(f'Negative temperature in {path.name}:{lineno}')
                if steps and step <= steps[-1]:
                    raise ValueError(f'Nonmonotonic step numbers in {path.name}')
                steps.append(step)
            if not console and line.lstrip().startswith('Potential Energy (gmx-like)'):
                _real(line.split(':', 1)[1].strip())
                energy_record = True
    if not console and not energy_record:
        raise ValueError(f'No complete potential energy record in {path.name}')
    return steps


def check_run(workdir, *, managed=True):
    """Return RunResult; do not alter files or invoke Dynemol.

    Requires the final saved frame, final velocities, MM log and launcher log.
    Final step must be corroborated by a console or ancillary step counter.
    A saved frame at the endpoint is mandatory for continuation.
    New agent stages additionally require a valid binary coordinate checkpoint.
    Historical runs without agent metadata or sandbox.trunk remain readable.
    """
    root = Path(workdir).expanduser()
    result = RunResult()
    error, warn = result.errors.append, result.warnings.append
    card = root / 'card.inpt'
    try:
        values = _read_card(card)
        if (values.get('driver') != 'MM_Dynamics' or
                values.get('driver_mm', 'MM_Dynamics') != 'MM_Dynamics' or
                values.get('file_type') != 'structure' or values.get('file_format') != 'pdb'):
            raise ValueError('Only fresh classical MD segments with PDB input are supported')
        steps = int(values['n_t'])
        interval = int(values.get('mm_frame_step', '50'))
        log_interval = int(values.get('mm_log_step', '50'))
        start = _real(values.get('t_i', '0'))
        end = _real(values['t_f'])
        if steps <= 0 or interval <= 0 or log_interval <= 0 or end <= start:
            raise ValueError('Invalid simulation timing or output interval')
        dt_fs = (end-start)*1000/steps
        result.expected_steps = steps
    except (OSError, ValueError, KeyError) as exc:
        error(f'Card: {exc}')
        return result

    counters = {}

    # Check launcher log
    launcher_log = root / 'launcher_run.log'

    if launcher_log.is_file() or managed:
        try:
            console = _scan_log(launcher_log, console=True)
            if console:
                counters['launcher'] = console[-1]
        except (OSError, ValueError) as exc:
            error(f'Launcher log: {exc}')
    else:
        warn('Missing launcher log: manually executed simulation')

    # Check molecular dynamics log (unchanged)
    try:
        _scan_log(root/'log.trunk/MM_log.out')
    except (OSError, ValueError, IndexError) as exc:
        error(f'MM log: {exc}')


    series = {}
    for name, columns in [('nuclear_dyn', NUCLEAR), ('thermodynamics', THERMO)]:
        path = root/'ancillary.trunk'/f'{name}.dat'
        if not path.is_file():
            if name == 'thermodynamics' and _nvt(root):
                continue                  # NVT: Dynemol writes thermodynamics.dat only with a barostat
            warn(f'Missing {path.name}; corresponding series not checked')
            continue
        try:
            data = read_series(path, columns, dt_fs)
            series[name] = data
            counters[name] = int(data['step'][-1])
            if (data['temperature_K'] < 0).any():
                error(f'Negative temperature in {name}.dat')
            if name == 'nuclear_dyn' and (data['kinetic_eV'] < 0).any():
                error('Negative kinetic energy in nuclear_dyn.dat')
        except (OSError, ValueError) as exc:
            error(f'{name}: {exc}')
    if len(series) == 2:
        a, b = series['nuclear_dyn'], series['thermodynamics']
        if len(a['step']) != len(b['step']) or not (a['step'] == b['step']).all():
            error('Ancillary step grids differ')
        elif not (a['temperature_K'] == b['temperature_K']).all():
            error('Ancillary temperature columns disagree')
    if counters:
        result.last_step = max(counters.values())
        for name, last in counters.items():
            if last > steps:
                error(f'{name}: step {last} exceeds requested {steps}')
            elif last < steps:
                # Output may be sampled; accept an earlier last sample only
                # if another counter reaches the requested step.
                if last < (steps//log_interval)*log_interval:
                    error(f'{name}: last step {last} precedes expected log sample')
                else:
                    warn(f'{name}: last reported sample is {last}, not {steps}')
    if result.last_step != steps:
        error(f'Final integration step not confirmed: {result.last_step} / {steps}')

    try:
        if steps % interval:
            raise ValueError('n_t must be a multiple of MM_frame_step for continuation')
        frame = read_final_frame(root/'frames.pdb')
        result.final_time_ps = frame.time_ps
        if not math.isclose(frame.time_ps, end, rel_tol=0, abs_tol=0.500001e-6):
            error(f'Final frame time {frame.time_ps} != {end} ps')
        if interval == 1 and frame.model != steps:
            error(f'Final model {frame.model} != requested step {steps}')
        from .continuation import is_dwff
        keep_number = not is_dwff(root/'card.inpt')
        original = []
        with (root/'input.pdb').open() as stream:
            for line in stream:
                record = line[:6].strip()
                if record in ('MASTER', 'END'):
                    break
                if record in ('ATOM', 'HETATM'):
                    original.append(_identity(line, keep_number))
        if not original or original != [_identity(line, keep_number) for line in frame.atoms]:
            error('Final frame atom identity/order differs from input.pdb')
        for line in frame.atoms:
            for a, b in ((30,38), (38,46), (46,54)):
                _real(line[a:b].strip())
        if any(_real(frame.cell[a:b].strip()) <= 0 for a,b in ((9,15),(18,24),(27,33))):
            error('Invalid final cell lengths')
        velocities = root/'velocity_MM.out'
        rows = [line.split() for line in velocities.read_text().splitlines() if line.strip()]
        if len(rows) != len(frame.atoms) or any(len(row) != 3 for row in rows):
            error('Final velocity count or layout differs from final frame')
        else:
            for row in rows:
                for value in row:
                    _real(value)
        if requires_coordinate_restart(root):
            try:
                inspect_coordinate_restart(root / COORDS_OUTPUT,
                                           expected_atoms=len(frame.atoms),
                                           expected_step=steps)
                if (root / AGENT_METADATA).exists():
                    agent_input_mode(root)
            except (OSError, ValueError) as exc:
                error(f'Agent restart: {exc}')
    except (OSError, ValueError, IndexError) as exc:
        error(f'Final state: {exc}')
    return result
