"""Hand-off of a thermalized system: the input set for a production run.

Written only when thermalization passed screening AND the production-coupling check
passed. The source is the final instant of the passed production check, which already
ran at production settings (liquids: NPT, Berendsen, dt 0.2 fs, tau_T = tau_P = 0.1 ps;
frameworks: NVT, dt 0.2 fs, tau_T 0.1 ps).

RUN/production_input/ holds exactly what Dynemol needs, plus a provenance record:
    card.inpt          the production_check card (NPT or NVT, read_velocities = true);
                       length and output steps as in the check - adjust before running
    input.pdb          prepared atom records with the final coordinates and final box
    velocity_MM.inpt   velocities at the same instant (velocity_MM.out of the check)
    input.prm, RES.psf force field
    production.json    sources, SHA-256 hashes, final state (not read by Dynemol)

The agent never runs production. Coordinates come from PDB (0.001 A precision).
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .continuation import read_final_frame, _identity, _read_card, _real
from .card_validation import validate_card
from .errors import AgentError

STAGE = 'production_input'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atom_lines(path):
    lines = []
    for line in Path(path).read_text().splitlines():
        record = line[:6].strip()
        if record in ('MASTER', 'END'):
            break
        if record in ('ATOM', 'HETATM'):
            lines.append(line)
    return lines


def production_source(thermalization_dir):
    """production_check directory, or AgentError if the hand-off is not allowed."""
    path = Path(thermalization_dir)/'final_decision.json'
    if not path.is_file():
        raise AgentError('Thermalization has not finished (no final_decision.json).',
                         stage=STAGE, where=path.parent, fix='run thermalize first.')
    d = json.loads(path.read_text())
    if d.get('decision', {}).get('action') != 'passes_screening':
        raise AgentError('Thermalization did not pass screening; no production input is written.',
                         stage=STAGE, where=path, details=[d.get('decision', {}).get('reason', '')],
                         fix='review the thermalization history before going on.')
    check = d.get('production_check')
    if check is None:
        raise AgentError('The production-coupling check was not run; no production input is written.',
                         stage=STAGE, where=path,
                         fix='rerun thermalization without --no-production-check.')
    if check.get('status') != 'passes_screening':
        raise AgentError('The production-coupling check did not pass; no production input is written.',
                         stage=STAGE, where=path,
                         details=[f"failing: {', '.join(check.get('failing', []))}"],
                         fix='review the check (shifts versus the thermalization window) before production.')
    return Path(check['directory']), d


def write_production_input(run_root, output=None):
    """Write RUN/production_input from the passed production check; return its path."""
    root = Path(run_root).expanduser().resolve()
    output = Path(output).expanduser().resolve() if output else root/'production_input'
    if output.exists():
        raise AgentError('The production input directory already exists.', stage=STAGE, where=output,
                         fix=f'remove it (rm -rf {output}) to write it again.')
    source, decision = production_source(root/'thermalization')
    card = _read_card(source/'card.inpt')
    residues = [v for k, v in card.items() if k.endswith('%residue')]
    forcefield = ['input.prm'] + [f'{r}.psf' for r in residues]
    for name in ['card.inpt', 'input.pdb', 'frames.pdb', 'velocity_MM.out'] + forcefield:
        if not (source/name).is_file():
            raise AgentError(f'{name} is missing from the production check.', stage=STAGE,
                             where=source)

    # Final instant: the last frame must be the last integration step.
    steps, interval = int(card['n_t']), int(card.get('mm_frame_step', '50'))
    t_f = _real(card['t_f'])
    if steps % interval:
        raise AgentError('n_t is not a multiple of MM_frame_step, so the last frame is not the last step.',
                         stage=STAGE, where=source/'card.inpt')
    frame = read_final_frame(source/'frames.pdb')
    if not math.isclose(frame.time_ps, t_f, abs_tol=0.500001e-6):
        raise AgentError(f'Last frame is at {frame.time_ps} ps, not at the end ({t_f} ps); '
                         'coordinates and velocities would belong to different instants.',
                         stage=STAGE, where=source/'frames.pdb')
    template = _atom_lines(source/'input.pdb')
    from .continuation import is_dwff
    keep_number = not is_dwff(card)
    if [_identity(a, keep_number) for a in template] != [_identity(a, keep_number) for a in frame.atoms]:
        raise AgentError('Final frame atom identity/order differs from input.pdb.', stage=STAGE,
                         where=source/'frames.pdb')

    # Prepared records (reliable element fields) with the final coordinates (columns 31-54).
    atoms = [t[:30] + f[30:54] + t[54:] for t, f in zip(template, frame.atoms)]
    remark = (f'REMARK   Dynemol-Agent production input: final frame of {source.name}, '
              f't={frame.time_ps:.6f} ps')

    with TemporaryDirectory(prefix='.production_input-', dir=root) as tmp:
        tmp = Path(tmp)
        (tmp/'input.pdb').write_text('\n'.join([remark, frame.cell, *atoms, 'MASTER', 'END']) + '\n')
        shutil.copy2(source/'card.inpt', tmp/'card.inpt')
        shutil.copy2(source/'velocity_MM.out', tmp/'velocity_MM.inpt')
        for name in forcefield:
            shutil.copy2(source/name, tmp/name)
        if card.get('read_velocities', '').strip().lower() not in ('true', 't', '.true.'):
            raise AgentError('The production check card does not read velocities.', stage=STAGE,
                             where=source/'card.inpt')
        prep = root/'preparation.json'
        kind = 'framework' if prep.is_file() and json.loads(prep.read_text()).get('kind') == 'framework' \
            else 'periodic'
        result = validate_card(tmp/'card.inpt', tmp/'input.pdb', tmp/'velocity_MM.inpt',
                               system_kind=kind)
        if not result.ok:
            raise AgentError('The production input failed validation.', stage=STAGE,
                             details=result.errors, where=source)
        stats = decision['production_check']['assessment'].get('statistics', {})
        npt = 'pressure_relaxation_time' in card      # frameworks run NVT: no barostat line
        files = ['card.inpt', 'input.pdb', 'velocity_MM.inpt'] + forcefield
        record = dict(
            created_at=datetime.now(timezone.utc).isoformat(),
            source_directory=str(source), source_time_ps=frame.time_ps, source_model=frame.model,
            box_record=frame.cell.strip(),
            card=dict(dt_fs=1000*t_f/steps, duration_ps=t_f, n_t=steps,
                      ensemble='NPT' if npt else 'NVT', thermostat=card.get('thermostat'),
                      temperature=card.get('temperature'), pressure=card.get('pressure'),
                      thermal_relaxation_time_ps=card.get('thermal_relaxation_time'),
                      pressure_relaxation_time_ps=card.get('pressure_relaxation_time'),
                      cutoff_radius_A=card.get('cutoff_radius'), damping_wolf=card.get('damping_wolf'),
                      mm_log_step=card.get('mm_log_step'), mm_frame_step=interval),
            production_check={k: dict(mean=v['mean'], two_se=2*v['block_se'])
                              for k, v in stats.items() if 'mean' in v and 'block_se' in v},
            card_warnings=list(result.warnings),
            notes=['Coordinates from PDB (0.001 A precision); velocities exact.',
                   'Length and output steps equal the production check: adjust t_f, n_t, '
                   'MM_log_step and MM_frame_step before running.'],
            files={n: _sha(tmp/n) for n in files})
        (tmp/'production.json').write_text(json.dumps(record, indent=2) + '\n')
        tmp.rename(output)
        tmp.mkdir()                 # let TemporaryDirectory clean up an empty directory
    from .report import result_block, short
    c = record['card']
    result_block(header=False, rows=[('production input', f'written: {short(output)}'),
                  ('', ', '.join(files)),
                  ('', f'{c["ensemble"]}, dt {c["dt_fs"]:g} fs, tau_T {c["thermal_relaxation_time_ps"]} ps'
                       + (f', tau_P {c["pressure_relaxation_time_ps"]} ps' if npt else '')
                       + f', {t_f:g} ps as in the check'),
                  ('', 'set t_f, n_t and the output steps in card.inpt, then run Dynemol there')])
    return output
