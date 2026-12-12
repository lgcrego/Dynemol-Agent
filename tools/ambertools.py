from pathlib import Path
import subprocess
import shutil
import json
import re
from decimal import Decimal, InvalidOperation, localcontext


def normalize_mol2_charges(source, output, net_charge=0):
    """Validate charge, applying a uniform correction only for small residuals."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    target = Decimal(str(net_charge))
    if not target.is_finite() or target != target.to_integral_value():
        raise ValueError('Expected a finite integer net charge')
    lines = source.read_text().splitlines(keepends=True)
    sections = [i for i, line in enumerate(lines) if line.strip() == '@<TRIPOS>ATOM']
    headers = [i for i, line in enumerate(lines) if line.strip() == '@<TRIPOS>MOLECULE']
    if len(sections) != 1 or len(headers) != 1:
        raise ValueError('Expected one MOLECULE and one ATOM section')
    try:
        expected = int(lines[headers[0]+2].split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError('Invalid MOL2 atom count') from exc
    records, ids = [], set()
    for i in range(sections[0]+1, len(lines)):
        line = lines[i]
        if line.lstrip().startswith('@<TRIPOS>'):
            break
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = list(re.finditer(r'\S+', line))
        if len(fields) < 9:
            raise ValueError(f'Missing MOL2 charge on line {i+1}')
        try:
            atom_id = int(fields[0].group())
            charge = Decimal(fields[8].group())
        except (ValueError, InvalidOperation) as exc:
            raise ValueError(f'Invalid MOL2 atom record on line {i+1}') from exc
        if atom_id <= 0 or atom_id in ids or not charge.is_finite():
            raise ValueError(f'Invalid atom ID or charge on line {i+1}')
        ids.add(atom_id)
        records.append((i, fields[8].span(), charge))
    if not records or len(records) != expected:
        raise ValueError('MOL2 atom count mismatch')
    with localcontext() as ctx:
        ctx.prec = 40
        before = sum((q for _, _, q in records), Decimal(0))
        residual = before - target
        if abs(residual) > Decimal('0.01'):
            raise ValueError(f'MOL2 charge residual {residual} e exceeds 0.01 e')
        normalize = abs(residual) > Decimal('0.000001')
        shift = -residual / len(records) if normalize else Decimal(0)
        after = before
        if normalize:
            after = Decimal(0)
            for i, (start, end), q in records:
                corrected = (q + shift).quantize(Decimal('0.000000000001'))
                lines[i] = lines[i][:start] + format(corrected, 'f') + lines[i][end:]
                after += corrected
        if abs(after-target) > Decimal('0.000001'):
            raise ValueError(f'Charge normalization residual {after-target} e')
    with output.open('x') as stream:
        stream.writelines(lines)
    return dict(action='normalized' if normalize else 'accepted',
                atoms=len(records), target_charge_e=float(target),
                original_charge_e=float(before), residual_before_e=float(residual),
                uniform_correction_e=float(shift), final_charge_e=float(after),
                residual_after_e=float(after-target),
                source=source.name, output=output.name)


def parameterize_molecule(
    source,
    residue,
    workdir,
    net_charge=0,
    multiplicity=1,
    charge_method="bcc",
    forcefield="gaff2"
):
    """
    Generate molecular force-field files using AmberTools.

    Returns the paths to the MOL2 and FRCMOD files.
    """

    source = Path(source).resolve(strict=True)
    workdir = Path(workdir).resolve()

    workdir.mkdir(parents=True, exist_ok=True)

    if forcefield not in ("gaff", "gaff2"):
        raise ValueError(f"Unknown force field: {forcefield}")

    mol2 = workdir / f"{residue}.mol2"
    frcmod = workdir / f"{residue}.frcmod"

    raw_mol2 = workdir / f"{residue}.raw.mol2"
    charge_log = workdir / "charge_normalization.json"

    for file in (mol2, frcmod, raw_mol2, charge_log):
        if file.exists():
            raise FileExistsError(file)

    # Copy the molecular structure to the working directory
    input_file = workdir / "molecule.pdb"

    if source != input_file:
        shutil.copyfile(source, input_file)

    # Antechamber: atom types and partial charges
    command = [
        "antechamber",
        "-i", input_file.name,
        "-fi", "pdb",
        "-o", raw_mol2.name,
        "-fo", "mol2",
        "-at", forcefield,
        "-c", charge_method,
        "-nc", str(net_charge),
        "-m", str(multiplicity),
        "-rn", residue
    ]

    run_command(command, workdir, "antechamber.log")

    if not raw_mol2.is_file() or raw_mol2.stat().st_size == 0:
        raise RuntimeError("Antechamber did not generate MOL2")

    try:
        report = normalize_mol2_charges(raw_mol2, mol2, net_charge)
    except ValueError as exc:
        charge_log.write_text(json.dumps({"action": "rejected", "error": str(exc),
                                          "source": raw_mol2.name}, indent=2) + "\n")
        raise
    charge_log.write_text(json.dumps(report, indent=2) + "\n")
    print(f"MOL2 charge: {report['action']}; "
          f"{report['original_charge_e']:.12g} -> {report['final_charge_e']:.12g} e; "
          f"see {charge_log}", flush=True)

    # parmchk2: supplementary force-field parameters
    command = [
        "parmchk2",
        "-i", mol2.name,
        "-f", "mol2",
        "-o", frcmod.name,
        "-s", "2" if forcefield == "gaff2" else "1"
    ]

    run_command(command, workdir, "parmchk2.log")

    if not frcmod.is_file() or frcmod.stat().st_size == 0:
        raise RuntimeError("parmchk2 did not generate FRCMOD")

    return mol2, frcmod


def run_command(command, workdir, logfile):
    """Execute an external program and retain its log."""

    log_file = workdir / logfile

    with log_file.open("w") as log:

        result = subprocess.run(
            command,
            cwd=workdir,
            stdout=log,
            stderr=subprocess.STDOUT
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"{command[0]} failed with exit code "
            f"{result.returncode}.\n"
            f"See {log_file}"
        )
