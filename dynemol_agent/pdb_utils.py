from pathlib import Path


def convert_to_dynemol(source, box, elements, output):
    """
    Convert a PDB structure to Dynemol's PDB format.

    Parameters
    ----------
    source : str or Path
        Original PDB file.
    box : tuple
        Box dimensions in angstroms.
    elements : dict
        Mapping of atom types to chemical elements.
    output : str or Path
        Output PDB file.
    """

    source = Path(source)
    output = Path(output)

    lx, ly, lz = box

    lines = [
        "REMARK   Structure prepared for Dynemol",
        f"CRYST1{lx:9.3f}{ly:9.3f}{lz:9.3f}"
        f"{90.0:7.2f}{90.0:7.2f}{90.0:7.2f} P 1           1"
    ]

    n_atoms = 0

    for line in source.read_text().splitlines():

        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        atom_type = line[12:16].strip()

        element = line[76:78].strip()

        if not element:
            element = elements.get(atom_type)

        if not element:
            raise ValueError(f"Unknown element for atom type {atom_type}")

        n_atoms += 1

        lines.append(
            f"ATOM  {n_atoms:5d}"
            f"{line[11:54]}"
            f"{1.0:6.2f}{0.0:6.2f}"
            f"{'':10s}{element:>2s}"
        )

    if n_atoms == 0:
        raise ValueError("No atoms found in PDB file")

    lines.extend(["MASTER", "END"])

    output.write_text("\n".join(lines) + "\n")

    return output


def prepare_for_antechamber(source, elements, output):
    """
    Prepare a molecular PDB file for Antechamber.

    Assign unique atom names and explicit chemical elements,
    preserving coordinates, atom ordering and connectivity.
    """

    source = Path(source)
    output = Path(output)

    counters = {}
    lines = []

    for line in source.read_text().splitlines():

        if line.startswith(("ATOM  ", "HETATM")):

            atom_type = line[12:16].strip()

            element = elements.get(atom_type)

            if not element:
                element = line[76:78].strip()

            if not element:
                raise ValueError(
                    f"Unknown element for atom type {atom_type}"
                )

            # Generate unique atom names
            counters[element] = counters.get(element, 0) + 1
            atom_name = f"{element}{counters[element]}"

            if len(atom_name) > 4:
                raise ValueError(f"Atom name too long: {atom_name}")

            line = line.ljust(80)

            line = (
                line[:12]
                + f"{atom_name:^4s}"
                + line[16:76]
                + f"{element:>2s}"
                + line[78:]
            )

        lines.append(line)

    output.write_text("\n".join(lines) + "\n")

    return output


def check_intermolecular_distances(source, box, periodic=True):
    """
    Calculate the minimum intermolecular atomic distance.

    Assumes an orthorhombic simulation box and unique
    residue numbers for individual molecules.

    All distances are in angstroms.
    """

    import numpy as np

    coordinates = []
    residues = []
    atom_types = []
    atom_ids = []

    for line in Path(source).read_text().splitlines():

        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        atom_ids.append(int(line[6:11]))
        atom_types.append(line[12:16].strip())
        residues.append(int(line[22:29]))

        coordinates.append([
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54])
        ])

    xyz = np.asarray(coordinates)
    residues = np.asarray(residues)
    box = np.asarray(box, dtype=float)

    if len(np.unique(residues)) < 2:
        raise ValueError("At least two molecules are required")

    if np.any(box <= 0):
        raise ValueError("Invalid box dimensions")

    rmin = np.inf
    closest = None

    for i in range(len(xyz) - 1):

        dr = xyz[i+1:] - xyz[i]

        if periodic:
            dr -= box * np.rint(dr / box)

        distances = np.linalg.norm(dr, axis=1)

        # Exclude intramolecular distances
        distances[residues[i+1:] == residues[i]] = np.inf

        k = np.argmin(distances)

        if distances[k] < rmin:

            rmin = distances[k]
            closest = (i, i + 1 + k)

    i, j = closest

    return {
        "minimum_distance": float(rmin),
        "atom_ids": (atom_ids[i], atom_ids[j]),
        "atom_types": (atom_types[i], atom_types[j]),
        "residues": (int(residues[i]), int(residues[j]))
    }
