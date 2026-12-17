"""Minimal synchronous interface to the installed Dynemol launcher."""
from pathlib import Path
import subprocess
import hashlib
import json
import math
import os
import re
import struct


AGENT_METADATA = "agent_restart.json"
COORDS_INPUT = Path("sandbox.trunk/coords.inpt")
COORDS_OUTPUT = Path("sandbox.trunk/coords.out")


def inspect_coordinate_restart(path, *, expected_atoms=None, expected_step=None):
    """Validate Agent_Interface v1 stream layout without converting its contents.

    Header: char(8), three int32, three real64. Atom record: two int32,
    char(3), char(2), char(2), three real64. Native byte order is detected
    from the version field; actual reader/writer must use compatible encoding.
    Fortran remains responsible for topology/atom mapping validation.
    """
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(44)
        if len(raw) != 44 or raw[:8] != b"DYNCOORD":
            raise ValueError(f"Invalid coordinate restart header: {path}")
        if raw[8:12] == struct.pack("<i", 1):
            endian = "<"
        elif raw[8:12] == struct.pack(">i", 1):
            endian = ">"
        else:
            raise ValueError(f"Unsupported coordinate restart version: {path}")
        _, version, count, step, *box = struct.unpack(endian + "8siii3d", raw)
        if count <= 0 or step < 0 or not all(math.isfinite(x) and x > 0 for x in box):
            raise ValueError(f"Invalid coordinate restart state: {path}")
        if expected_atoms is not None and count != expected_atoms:
            raise ValueError(f"Coordinate restart atom count {count} != {expected_atoms}: {path}")
        if expected_step is not None and step != expected_step:
            raise ValueError(f"Coordinate restart step {step} != {expected_step}: {path}")
        record = struct.Struct(endian + "ii3s2s2s3d")
        if os.fstat(stream.fileno()).st_size != 44 + count * record.size:
            raise ValueError(f"Incorrect coordinate restart file length: {path}")
        for i in range(1, count + 1):
            data = stream.read(record.size)
            if len(data) != record.size:
                raise ValueError(f"Truncated coordinate restart record: {path}")
            atom_id, _, _, _, _, *xyz = record.unpack(data)
            if atom_id != i or not all(math.isfinite(x) for x in xyz):
                raise ValueError(f"Invalid coordinate restart atom {i}: {path}")
        if stream.read(1):
            raise ValueError(f"Unexpected coordinate restart trailing data: {path}")
    return {"version": version, "atoms": count, "step": step, "box": tuple(box)}


def _atom_count(pdb):
    count = 0
    with Path(pdb).open() as stream:
        for line in stream:
            name = line[:6].strip()
            if name in ("MASTER", "END"):
                break
            if name in ("ATOM", "HETATM"):
                count += 1
    if count == 0:
        raise ValueError(f"No atomic records: {pdb}")
    return count


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def requires_coordinate_restart(workdir):
    """Distinguish new agent stages from historical PDB-only runs.

    Root metadata is Python-only, so deleting sandbox.trunk cannot silently
    turn a newly managed run into a legacy source.
    """
    root = Path(workdir)
    return (root / AGENT_METADATA).exists() or (root / "sandbox.trunk").exists()


def _write_agent_metadata(root, binary):
    metadata = {"version": 1, "input_mode": "binary" if binary else "pdb"}
    if binary:
        metadata["input_sha256"] = _digest(root / COORDS_INPUT)
    with (root / AGENT_METADATA).open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")


def agent_input_mode(root):
    """Check prepared restart intent, not merely presence of a binary file."""
    root = Path(root)
    path = root / COORDS_INPUT
    marker = root / AGENT_METADATA
    if marker.exists():
        metadata = json.loads(marker.read_text())
        if not isinstance(metadata, dict) or metadata.get("version") != 1:
            raise ValueError(f"Invalid agent metadata: {marker}")
        mode = metadata.get("input_mode")
        if mode not in ("pdb", "binary"):
            raise ValueError(f"Invalid agent input mode: {marker}")
        if mode == "pdb" and path.exists():
            raise ValueError(f"Unexpected binary input for PDB initialization: {path}")
        if mode == "binary" and metadata.get("input_sha256") != _digest(path):
            raise ValueError(f"Binary input checksum mismatch: {path}")
    else:
        mode = "binary" if path.exists() else "pdb"
    if mode == "binary":
        inspect_coordinate_restart(path, expected_atoms=_atom_count(root / "input.pdb"))
        if not (root / "velocity_MM.inpt").is_file():
            raise FileNotFoundError(root / "velocity_MM.inpt")
        values = {}
        for line in (root / "card.inpt").read_text().splitlines():
            active = line.split("!", 1)[0]
            if "=" in active:
                key, value = active.split("=", 1)
                values[re.sub(r"\s+", "", key).casefold()] = value.strip().casefold()
        if values.get("read_velocities") not in ("true", "t", ".true.", "t_"):
            raise ValueError("Binary continuation requires read_velocities=true")
    return mode


LAUNCHER_ENV = 'DYNEMOL_AGENT_LAUNCHER'


def resolve_launcher(launcher=None):
    """The launcher script: the given path, else $DYNEMOL_AGENT_LAUNCHER; AgentError if neither."""
    from .errors import AgentError
    value = launcher or os.environ.get(LAUNCHER_ENV)
    if not value:
        raise AgentError('No Dynemol launcher given.', stage='launcher',
                         fix=f'give --launcher PATH or export {LAUNCHER_ENV}=PATH '
                             '(examples/launcher/run-dynemol.sh is a template).')
    path = Path(value).expanduser()
    if not path.is_file():
        raise AgentError('The Dynemol launcher script does not exist.', stage='launcher', where=path,
                         fix=f'check --launcher or {LAUNCHER_ENV}.')
    return path.resolve()


def _execute(workdir, launcher, mode):
    workdir = Path(workdir).expanduser().resolve(strict=True)
    launcher = resolve_launcher(launcher)
    if not workdir.is_dir():
        raise ValueError('Expected a simulation directory')
    for name in ('card.inpt', 'input.pdb'):
        if not (workdir / name).is_file():
            raise FileNotFoundError(workdir / name)
    # Avoid overwriting existing simulation results, including preview results.
    for name in ('log.trunk', 'ancillary.trunk', 'frames.pdb', 'velocity_MM.out',
                 COORDS_OUTPUT):
        if (workdir / name).exists():
            raise FileExistsError(workdir / name)
    input_mode = agent_input_mode(workdir)
    if not (workdir / AGENT_METADATA).exists():
        _write_agent_metadata(workdir, input_mode == 'binary')
    env = os.environ.copy()
    env['AGENT'] = 'ON'
    env['AGENT_RESUME'] = 'ON' if input_mode == 'binary' else 'OFF'
    command = ['bash', str(launcher)]
    if mode == 'preview':
        command.append('preview')
    log = workdir / f'launcher_{mode}.log'
    with log.open('x') as output:
        result = subprocess.run(command, cwd=workdir, stdout=output,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env)
    if result.returncode != 0:
        raise RuntimeError(f'Dynemol {mode} exited with code {result.returncode}; see {log}')
    return log


def preview(workdir, launcher=None):
    """Run the launcher in preview mode; return the captured console log."""
    return _execute(workdir, launcher, 'preview')


def run(workdir, launcher=None):
    """Start a fresh simulation; zero exit status is not scientific validation."""
    return _execute(workdir, launcher, 'run')


def write_card(template, output, updates):
    """Write a new card from a template; values use Dynemol input syntax.

    Only existing, active assignments may be changed. Key case and whitespace
    are ignored for matching, but original spelling and spacing are preserved.
    The output must not already exist.
    """
    import re

    def normalize(key):
        return re.sub(r'\s+', '', key).casefold()

    template = Path(template).expanduser()
    output = Path(output).expanduser()
    requested = {}
    for key, value in updates.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError('Expected a nonempty parameter name')
        name = normalize(key)
        if name in requested:
            raise ValueError(f'Duplicate update: {key}')
        if isinstance(value, bool):
            value = 'true' if value else 'false'
        value = str(value).strip()
        if not value or any(c in value for c in '\n\r!'):
            raise ValueError(f'Invalid value for {key}')
        requested[name] = (key, value)

    found = set()
    lines = []
    for line in template.read_text().splitlines(keepends=True):
        body = line.rstrip('\r\n')
        ending = line[len(body):]
        active, marker, comment = body.partition('!')
        match = re.fullmatch(r'(\s*[^=]+?\s*=\s*)(.*?)(\s*)', active)
        if match:
            name = normalize(match.group(1).split('=', 1)[0])
            if name in requested:
                if name in found:
                    raise ValueError(f'Duplicate template assignment: {requested[name][0]}')
                found.add(name)
                active = match.group(1) + requested[name][1] + match.group(3)
        lines.append(active + marker + comment + ending)

    missing = requested.keys() - found
    if missing:
        raise KeyError('Unknown card parameters: ' + ', '.join(
            requested[name][0] for name in sorted(missing)))
    with output.open('x') as handle:
        handle.write(''.join(lines))
    return output


def prepare_run(workdir, structure, forcefield_files, card_template,
                updates=None, velocities=None, *, system_kind=None, coordinates=None):
    """Assemble and validate a new classical MD directory, without running it.

    Inputs must already use Dynemol formats. Explicitly supply all force-field
    files, including any specialized parameters. Return ValidationResult;
    warnings are retained. On failure remove only the newly created directory.
    coordinates, if supplied, is an Agent_Interface binary checkpoint.
    """
    import re
    import shutil
    from .card_validation import validate_card

    workdir = Path(workdir).expanduser().absolute()
    structure = Path(structure).expanduser()
    template = Path(card_template).expanduser()
    files = [Path(p).expanduser() for p in forcefield_files]
    velocity = Path(velocities).expanduser() if velocities is not None else None
    coords = Path(coordinates).expanduser() if coordinates is not None else None
    reserved = {'input.pdb', 'card.inpt', 'velocity_MM.inpt', 'makefile',
                'sandbox.trunk', AGENT_METADATA}
    names = [p.name for p in files]
    if len(names) != len(set(names)) or reserved.intersection(names):
        raise ValueError('Duplicate or reserved force-field filename')
    for path in [structure, template, *files] + [p for p in (velocity, coords) if p is not None]:
        if not path.is_file():
            raise FileNotFoundError(path)
    workdir.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copy2(structure, workdir / 'input.pdb')
        for path in files:
            shutil.copy2(path, workdir / path.name)
        if velocity is not None:
            shutil.copy2(velocity, workdir / 'velocity_MM.inpt')
        card = write_card(template, workdir / 'card.inpt', updates or {})
        result = validate_card(card, workdir / 'input.pdb',
                               workdir / 'velocity_MM.inpt' if velocity is not None else None,
                               system_kind=system_kind)
        # Check presence of the standard topology files, not their contents.
        values = {}
        for line in card.read_text().splitlines():
            active = line.split('!', 1)[0]
            if '=' in active:
                key, value = active.split('=', 1)
                values[re.sub(r'\s+', '', key).casefold()] = value.strip()
        fmt = values.get('mm_input_format')
        residues = [v for k, v in values.items()
                    if re.fullmatch(r'species\(\d+\)%residue', k)]
        if fmt in ('GAFF', 'NAMD'):
            required = ['input.prm'] + [r + '.psf' for r in residues]
        elif fmt == 'GMX':
            required = ['topol.top'] + [r + '.itp' for r in residues]
        else:
            required = []
            result.errors.append('Unsupported or missing MM_input_format')
        for name in required:
            if name not in names:
                result.errors.append(f'Missing force-field file: {name}')
        if not result.ok:
            raise ValueError('Input validation failed:\n' + '\n'.join(result.errors))
        if coords is not None:
            if velocity is None:
                raise ValueError('Binary continuation requires restart velocities')
            inspect_coordinate_restart(coords, expected_atoms=_atom_count(structure))
            (workdir / COORDS_INPUT).parent.mkdir()
            shutil.copy2(coords, workdir / COORDS_INPUT)
            if _digest(coords) != _digest(workdir / COORDS_INPUT):
                raise ValueError('Coordinate restart copy checksum mismatch')
        _write_agent_metadata(workdir, coords is not None)
        agent_input_mode(workdir)
        return result
    except BaseException:
        shutil.rmtree(workdir)
        raise
