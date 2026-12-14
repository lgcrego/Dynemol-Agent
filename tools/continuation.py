"""Prepare a new classical MD segment from a completed Dynemol segment."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import re

from .dynemol import (prepare_run, COORDS_OUTPUT, inspect_coordinate_restart,
                      requires_coordinate_restart)


@dataclass(frozen=True)
class Frame:
    model: int
    time_ps: float
    cell: str
    atoms: tuple[str, ...]


def _real(value):
    x = float(str(value).lower().replace("d", "e"))
    if not math.isfinite(x):
        raise ValueError("Nonfinite real value")
    return x


def _identity(line, residue_number=True):
    """Return the atomic identity using Dynemol's PDB conventions.

    The chemical element field (columns 77-78) is informational
    and is deliberately excluded from identity comparisons. With
    residue_number=False (dissociative water) the residue number is
    excluded too: Dynemol renumbers a proton when it changes oxygen.
    """

    fragment = line[21:22].strip() or "X"

    return (
        line[6:11].strip(),     # Atom serial number
        line[11:16].strip(),    # Atom type
        line[17:20].strip(),    # Residue name
        fragment,              # Fragment identifier
    ) + ((line[22:29].strip(),) if residue_number else ())   # Residue number


def is_dwff(card):
    """True when a card (path or parsed dict) uses Dynemol's dissociative water model."""
    values = card if isinstance(card, dict) else _read_card(card)
    return values.get("use_dwff_type", "none").strip().casefold() not in ("", "none")


def read_final_frame(trajectory):
    """Read native TITLE/CRYST1/MODEL/atoms/MASTER/END trajectory blocks.

    A truncated final block is an error, not a reason to use an older frame.
    Only one frame is retained in memory.
    """
    last = None
    title = cell = model = None
    atoms = []
    master = False
    with Path(trajectory).open() as stream:
        for n, raw in enumerate(stream, 1):
            line = raw.rstrip("\r\n")
            record = line[:6].strip()
            if not line.strip():
                continue
            if record == "TITLE":
                if title is not None:
                    raise ValueError(f"Incomplete frame before line {n}")
                match = re.search(r"\bt\s*=\s*(\S+)", line)
                if not match:
                    raise ValueError(f"Missing frame time at line {n}")
                title = _real(match.group(1))
                cell = model = None
                atoms = []
                master = False
            elif title is None:
                # Native trajectory has an initial free-text title.
                if n == 1 and last is None:
                    continue
                raise ValueError(f"Unexpected record outside frame at line {n}")
            elif record == "CRYST1" and cell is None and model is None:
                cell = line
            elif record == "MODEL" and cell is not None and model is None:
                model = int(line[6:].strip())
            elif record in ("ATOM", "HETATM") and model is not None and not master:
                atoms.append(line)
            elif record == "MASTER" and atoms and not master:
                master = True
            elif record == "END" and master:
                if last is not None:
                    if model <= last.model or title < last.time_ps:
                        raise ValueError("Nonmonotonic trajectory; possible appended run")
                    if len(atoms) != len(last.atoms):
                        raise ValueError("Atom count changes between frames")
                last = Frame(model, title, cell, tuple(atoms))
                title = None
            else:
                raise ValueError(f"Unexpected trajectory record at line {n}: {record}")
    if title is not None:
        raise ValueError("Final trajectory frame is incomplete")
    if last is None:
        raise ValueError("No complete trajectory frames found")
    return last


def _read_card(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        active = line.split("!", 1)[0]
        if "=" in active:
            key, value = active.split("=", 1)
            name = re.sub(r"\s+", "", key).casefold()
            if name in values:
                raise ValueError(f"Duplicate card assignment: {name}")
            values[name] = value.strip()
    return values


def prepare_continuation(previous, workdir, forcefield_files, *,
                         duration_ps, steps, updates=None, system_kind=None):
    """Prepare a new segment using the previous final frame and velocities.

    New agent sources require a valid binary checkpoint. Historical sources
    without agent metadata or sandbox.trunk may seed the first new run.
    Segment time starts at zero. Force-field files must come from the previous
    directory. Only existing integration/coupling settings may be updated.
    Returns the ValidationResult from prepare_run; does not launch Dynemol.
    """
    previous = Path(previous).expanduser().resolve(strict=True)
    workdir = Path(workdir).expanduser().resolve()
    if workdir.exists():
        raise FileExistsError(workdir)
    if previous in workdir.parents:
        raise ValueError("Use a separate directory outside the previous run")

    card = previous / "card.inpt"
    values = _read_card(card)
    if (values.get("driver") != "MM_Dynamics"
            or values.get("driver_mm", "MM_Dynamics") != "MM_Dynamics"
            or values.get("file_type") != "structure"
            or values.get("file_format") != "pdb"):
        raise ValueError("Only classical MD with PDB input is supported")
    old_steps = int(values["n_t"])
    interval = int(values.get("mm_frame_step", "50"))
    start = _real(values.get("t_i", "0"))
    end = _real(values["t_f"])
    if old_steps <= 0 or interval <= 0 or end <= start:
        raise ValueError("Invalid source simulation timing")
    if old_steps % interval:
        raise ValueError("Source n_t must be a multiple of MM_frame_step")

    frame = read_final_frame(previous / "frames.pdb")
    # TITLE time is printed to six decimal places in the tested format.
    tolerance = 0.500001e-6
    if not math.isclose(frame.time_ps, end, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"Final frame time {frame.time_ps} != expected {end} ps")
    # In the tested format MODEL is the integration step when every step
    # is saved. Do not assume this convention for other frame intervals.
    if interval == 1 and frame.model != old_steps:
        raise ValueError(f"Final model {frame.model} != expected step {old_steps}")

    dwff = is_dwff(card)
    original_lines = []
    with (previous / "input.pdb").open() as stream:
        for line in stream:
            record = line[:6].strip()
            if record in ("MASTER", "END"):
                break
            if record in ("ATOM", "HETATM"):
                original_lines.append(line.rstrip("\n"))
    original = [_identity(line, not dwff) for line in original_lines]
    if not original or original != [_identity(line, not dwff) for line in frame.atoms]:
        raise ValueError("Final frame atom identity/order differs from input.pdb")
    # Dissociative water: keep the original residue numbering (one OX and two HX per
    # molecule, as in the card) and take only the coordinates from the final frame;
    # Dynemol reassigns protons to their nearest oxygen itself.
    atoms = ([o[:30] + f[30:54] + o[54:] for o, f in zip(original_lines, frame.atoms)]
             if dwff else frame.atoms)

    velocity = previous / "velocity_MM.out"
    if not velocity.is_file():
        raise FileNotFoundError(velocity)
    # prepare_run/validate_card also checks velocity length and finite values.

    coordinates = None
    if requires_coordinate_restart(previous):
        coordinates = previous / COORDS_OUTPUT
        inspect_coordinate_restart(coordinates, expected_atoms=len(frame.atoms),
                                   expected_step=old_steps)

    files = [Path(f).expanduser().resolve(strict=True) for f in forcefield_files]
    if any(f.parent != previous for f in files):
        raise ValueError("Supply force-field files from the previous directory")

    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    duration = _real(duration_ps)
    if duration <= 0:
        raise ValueError("duration_ps must be positive")

    allowed = {"thermostat", "temperature", "thermal_relaxation_time",
               "pressure", "pressure_relaxation_time", "cutoff_radius",
               "damping_wolf", "mm_log_step", "mm_frame_step"}
    changes = {}
    for key, value in (updates or {}).items():
        normalized = re.sub(r"\s+", "", key).casefold()
        if normalized not in allowed:
            raise ValueError(f"Unsupported continuation update: {key}")
        if normalized in changes:
            raise ValueError(f"Duplicate update: {key}")
        changes[normalized] = value
    new_interval = int(changes.get("mm_frame_step", interval))
    if new_interval <= 0 or steps % new_interval:
        raise ValueError("New steps must be a multiple of MM_frame_step")
    changes.update(t_i="0.d0", t_f=format(duration, ".16g"), n_t=steps,
                   read_velocities=True)

    # Preserve the original coordinate fields, box and atom order verbatim.
    # MODEL is a trajectory record, not needed in a standalone input.pdb.
    with TemporaryDirectory(prefix="dynemol-continuation-") as temp:
        structure = Path(temp) / "input.pdb"
        structure.write_text(
            f"REMARK   Continued from {previous.name}, "
            f"model {frame.model}, t={frame.time_ps:.6f} ps\n"
            + frame.cell + "\n" + "\n".join(atoms) + "\nMASTER\nEND\n"
        )
        result = prepare_run(workdir, structure, files, card, changes, velocity,
                             system_kind=system_kind, coordinates=coordinates)
        if coordinates is None:
            result.warnings.append('Legacy source: initial coordinates restored from PDB; '
                                   'subsequent agent stages require binary restart.')
        return result
