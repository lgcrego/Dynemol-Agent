from pathlib import Path
import subprocess


def generate_structure(
    molecules,
    box,
    workdir,
    tolerance=2.0,
    seed=12345,
    executable="packmol",
    periodic=True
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

    # Molecular species
    for file, number in molecules.items():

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

    if result.returncode != 0:
        raise RuntimeError(
            f"Packmol failed with exit code {result.returncode}.\n"
            f"See {log_file}"
        )

    if not output_file.is_file():
        raise RuntimeError(f"Packmol failed. Check {log_file}")

    if "Success!" not in log_file.read_text():
        raise RuntimeError(f"Packing unsuccessful. Check {log_file}")

    return output_file
