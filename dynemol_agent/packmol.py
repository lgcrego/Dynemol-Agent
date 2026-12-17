from pathlib import Path
import subprocess


def generate_structure(
    molecules,
    box,
    workdir,
    tolerance=2.0,
    seed=12345,
    executable="packmol",
    periodic=True,
    centered=()
):
    """
    Generate a molecular configuration using Packmol.

    Parameters
    ----------
    molecules : dict
        Molecular PDB files and their respective quantities.
    box : tuple
        Box dimensions (Lx, Ly, Lz) in angstroms.
    workdir : str or Path
        Working directory.
    tolerance : float
        Minimum intermolecular atomic distance in angstroms.
    seed : int
        Random seed.
    executable : str
        Packmol executable.
    periodic : bool
        Enable periodic boundary conditions.
    centered : iterable of str or Path
        Files (each with number 1) fixed with their centre at the box centre.

    Returns
    -------
    Path
        Path to the generated PDB file.
    """

    molecules = {
        Path(file).resolve(strict=True): number
        for file, number in molecules.items()
    }

    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    lx, ly, lz = box

    lines = [
        f"tolerance {tolerance}",
        "filetype pdb",
        "output packed.pdb",
        f"seed {seed}"
    ]

    # Periodic boundary conditions
    if periodic:
        lines.append(f"pbc {lx} {ly} {lz}")

    lines.append("")

    centered = {Path(f).resolve(strict=True) for f in centered}
    for file in centered:
        if molecules.get(file) != 1:
            raise ValueError(f"A centred structure must have number 1: {file}")

    # Molecular species
    for file, number in molecules.items():

        if file in centered:
            lines.extend([
                f"structure {file}",
                "  number 1",
                "  resnumbers 3",
                "  center",
                f"  fixed {lx/2} {ly/2} {lz/2} 0. 0. 0.",
                "end structure",
                ""
            ])
            continue

        lines.extend([
            f"structure {file}",
            f"  number {number}",
            "  resnumbers 3",
            f"  inside box 0.0 0.0 0.0 {lx} {ly} {lz}",
            "end structure",
            ""
        ])

    input_file = workdir / "packmol.inp"
    output_file = workdir / "packed.pdb"
    log_file = workdir / "packmol.log"

    if output_file.exists():
        raise FileExistsError(output_file)

    input_file.write_text("\n".join(lines) + "\n")

    # Execute Packmol
    with input_file.open("r") as inp, log_file.open("w") as log:

        result = subprocess.run(
            [executable],
            stdin=inp,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=workdir
        )

    log = log_file.read_text(errors="replace")
    if result.returncode != 0 or not output_file.is_file() or "Success!" not in log:
        # Show Packmol's own words: lines mentioning an error, else the end of its log.
        lines = [l.rstrip() for l in log.splitlines() if l.strip()]
        shown = [l for l in lines if "ERROR" in l.upper()] or lines[-15:]
        raise RuntimeError(
            f"Packmol failed (exit code {result.returncode}); its log {log_file} says:\n"
            + "\n".join("  | " + l for l in shown[:20])
        )

    return output_file
