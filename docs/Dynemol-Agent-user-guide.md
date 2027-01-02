# Dynemol-Agent — User guide

**Version 0.4.0 · December 2026**

DynEMol research group · Department of Physics · Universidade Federal de Santa Catarina (UFSC)

> Scope: classical molecular dynamics, with screened thermalization, of two kinds of system: fully flexible liquids and solutions — pure liquids from SMILES (Mode 1) and any system with a Dynemol-ready force field (Mode 2), including Dynemol's dissociative water — and periodic covalent frameworks (COFs) at a fixed cell, with GAFF2 parameters and AM1-BCC charges. Passing the screening is strong evidence of a stable, on-target state, not a proof of equilibrium for every property.

## Contents

1. [Overview](#1-overview)
2. [Installation and environment](#2-installation-and-environment)
3. [Repository organization](#3-repository-organization)
4. [Quick starts](#4-quick-starts)
5. [Liquids and solutions: preparation and force fields](#5-liquids-and-solutions-preparation-and-force-fields)
6. [Liquids: preliminary relaxation](#6-liquids-preliminary-relaxation)
7. [Liquids: thermalization](#7-liquids-thermalization)
8. [Liquids: physical and statistical assessment](#8-liquids-physical-and-statistical-assessment)
9. [Analysis and visualization](#9-analysis-and-visualization)
10. [Periodic frameworks (COFs)](#10-periodic-frameworks-cofs)
11. [Inputs, outputs and restart semantics](#11-inputs-outputs-and-restart-semantics)
12. [Python interfaces and module map](#12-python-interfaces-and-module-map)
13. [Validation and troubleshooting](#13-validation-and-troubleshooting)
14. [Production, reproducibility and limitations](#14-production-reproducibility-and-limitations)
15. [Further documentation](#15-further-documentation)

## 1. Overview

Dynemol-Agent is a Python orchestration and analysis layer for the [Dynemol Fortran simulation engine](https://github.com/lgcrego/Dynemol). It prepares molecular liquids, solutions and periodic covalent frameworks, invokes external tools, organizes MD stages, validates outputs, estimates thermal and statistical properties, and extends thermalization in fixed segments within a specified computational budget. Dynemol itself performs force evaluation and integration of the equations of motion. AmberTools supplies GAFF2 parameterization; Packmol generates initial configurations; ParmEd reads Amber topologies for conversion.

The scientific objective is to reduce manual supervision without replacing physical judgment with a fixed simulation duration. In particular, a molecular thermostat can regulate center-of-mass motion while internal molecular degrees of freedom remain far from equipartition. The agent treats these temperatures separately and does not use a filtered trend alone to certify equilibrium.

```mermaid
flowchart TD
    A1[Mode 1: SMILES] --> B1[RDKit / AmberTools / ParmEd]
    A2[Mode 2: input.prm + PSFs, optional PDBs or system PDB] --> B2[checks, geometry from PSF]
    B1 --> B[Packmol, or the supplied structure]
    B2 --> B
    B --> C[Validated inputs and manifest]
    C --> D[Four-stage preliminary relaxation]
    D --> R[Internal-temperature reset]
    R --> E[20 ps thermalization pilot]
    E --> G[Execution validation and screening of the trailing 20 ps]
    G --> H{Decision}
    H -->|Fails, budget left| I[10 ps extension]
    I --> G
    H -->|Passes| P[10 ps check at production coupling]
    P --> J[Production input set written]
    H -->|Budget exhausted| K[Review the failing criteria]
    H -->|Validation failure| L[Diagnose and preserve evidence]
```

The flowchart shows the liquid route. Periodic frameworks (chapter 10) follow a shorter NVT route at a fixed cell: preparation with a relax-and-recharge step for the charges, a 2 ps relaxation, then the same pilot, extension and production-check logic, screening temperature and potential energy.

Stages A (preparation), B (preliminary relaxation) and C (thermalization) are implemented as explicit workflows for both routes. Production MD and system-specific physical analysis (Stages D/E) remain researcher-directed. The engine supports additional electronic and QM/MM capabilities; these are not managed by the agent.

## 2. Installation and environment

### 2.1 Prerequisites

Linux, Bash, Git, Python 3.11 (development environment), an independently built compatible Dynemol executable and launcher, AmberTools24 (antechamber, parmchk2 and tleap; am1bcc and atomtype for frameworks), and Packmol with periodic packing support (21.2.3 used during development; liquids only). The engine must support the agent coordinate checkpoint interface and effective thermal metadata. See the separate [Dynemol engine guide](Dynemol_user_guide.pdf) for building the Fortran engine; verify your actual engine branch and compiler requirements. The engine guide describes its master branch, not necessarily the agent-tested SingleNode build.

Clone the repository:

```bash
git clone https://github.com/lgcrego/Dynemol-Agent.git
cd Dynemol-Agent
```

All subsequent commands assume the repository root and Bash. Dynemol itself must be the `SingleNode` branch of [lgcrego/dynemol](https://github.com/lgcrego/dynemol) from December 2026 or later: it contains the agent interface (`Agent_Interface.f`, binary restart in `sandbox.trunk/`), element symbols read from the PDB, and the thermal groups needed for dissociative water mixed with other molecules.

### 2.2 Python environment

For a new installation (do not recreate an existing working environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
```

`pyproject.toml` declares the package (`dynemol_agent`), its minimum dependency versions and two commands: `dynemol-agent` (same as `python3 -m dynemol_agent.liquid_workflow`) and `dynemol-agent-plot` (same as `python3 -m dynemol_agent.visualization`). `requirements.txt` keeps the exact versions verified in development. With the editable install, edits in the checkout take effect without reinstalling; the `python3 -m dynemol_agent...` form keeps working from the repository root.

Versions verified in development (`requirements.txt`):

| Dependency | Version | Role |
|---|---|---|
| NumPy | 2.4.1 | Numerical arrays and linear algebra |
| ParmEd | 4.3.1 | Amber topology reading and conversion |
| SciPy | 1.17.0 | Statistical and relaxation analysis |
| Matplotlib | 3.10.8 | Figures |
| RDKit | 2026.09.3 | Mode 1 structures from SMILES; Mode 2 molecules built from a PSF |
| pytest | 9.1.1 | Test suite (development only) |

`dynemol-agent check-env` lists the Python packages, programs and launcher it finds, and what each missing item is needed for.

### 2.3 External programs

Example development workstation setup; adapt the paths to your installation:

```bash
source "$HOME/programs/amber24/amber.sh"
export PATH="$HOME/programs/packmol/packmol-21.2.3:$PATH"
unset PYTHONPATH
source "$HOME/.venv/bin/activate"  # or the project .venv created above
export OPENBLAS_NUM_THREADS=1
command -v python3 packmol antechamber am1bcc atomtype parmchk2 tleap
python3 -m pip show numpy ParmEd scipy matplotlib
```

The `unset PYTHONPATH` avoids importing AmberTools' bundled Python packages in place of the intended virtual environment. Preserve other environment settings required by your engine. Set OpenMP threads according to your machine or allocation; `OPENBLAS_NUM_THREADS` is not the Dynemol OpenMP setting.

**Launcher.** The agent runs Dynemol through a launcher script: `--launcher PATH` on the command line, or else the environment variable `DYNEMOL_AGENT_LAUNCHER`; with neither, commands that run MD stop at once with a message. The script must run Dynemol synchronously in the stage directory, pass on the optional `preview` argument, keep the environment it receives (the agent sets `AGENT` and `AGENT_RESUME`), and return Dynemol's exit status. [`examples/launcher/run-dynemol.sh`](../examples/launcher/run-dynemol.sh) is a template. A scheduler submission command that returns before MD completes does not work. Test the launcher on a disposable run before starting a long workflow.

### 2.4 Installation check

```bash
dynemol-agent check-env
OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests
dynemol-agent run-all --help
dynemol-agent prepare-framework --help
```

The suite has 283 tests and runs with pytest (installed by `requirements.txt`, or `pip install -e '.[test]'`). Do not use `python3 -m unittest discover`: it finds only the 159 tests written as `unittest` classes and silently skips the others, all the framework tests among them. Tests that need RDKit or ParmEd are skipped where these are missing. With the full environment none is skipped. This checks the Python layer, not the external programs or the physics.

## 3. Repository organization

| Path | Purpose |
|---|---|
| `dynemol_agent/` | Python package (28 modules) implementing preparation, execution, analysis and control for liquids and frameworks |
| `dynemol_agent/data/cof/` | COF parameter sets: one frcmod file per set, torsions fitted to PBE0 for framework linkages (imine, azine, porphyrin meso-aryl; §10.7) |
| `tests/` | Regression tests and explicit scientific validation scripts |
| `tests/fixtures/` | Reference topologies and coordinates: CLB impropers, CLB relaxation data, and a framework cell (`frameworks/atfg_ketoenamine.xyz`) |
| `overrides/` | Validated supplementary GAFF2 parameters (`DMS.frcmod` for DMSO), suggested by name when needed |
| `examples/` | Inputs and commands of tested systems (Mode 1, water–acetonitrile, DWFF water–acetonitrile, heptazine in water) and a launcher template |
| `utils/` | Helpers: `proton_transfer_check.py` for dissociative water; `build_user_guide_pdf.py` rebuilds `docs/Dynemol-Agent-user-guide.pdf` from this guide (needs Chrome; `mmdc` for the flowcharts) |
| `docs/` | This guide, the Dynemol engine guide, known issues, development history and technical notes |
| `requirements.txt` | Verified Python dependencies |
| `simulations/` | Local generated simulation directories; excluded from Git |

Historical scripts were archived outside the active repository. The neutral GAFF2 liquid workflow (Mode 1) has a narrower scope than the engine; mixtures, ions, water models and other published force fields go through Mode 2.

## 4. Quick starts

### 4.1 A liquid: chlorobenzene

The following commands run the standard workflow for a **new** chlorobenzene system (100 molecules, 300 K, 1 atm, initial reference density 1.098 g/cm³) from its SMILES. Use a fresh directory; preparation never overwrites a run.

```bash
RUN=simulations/clb_tutorial
LAUNCHER="$DYNEMOL_AGENT_LAUNCHER"      # your launcher script (§2.3)
mkdir -p simulations
python3 -m dynemol_agent.liquid_workflow prepare \
    --smiles 'Clc1ccccc1' --residue CLB --formula C6H5Cl \
    --count 100 --density 1.098 --temperature 300 --pressure 1 \
    --output "$RUN"
```

Inspect the manifest and Amber logs before continuing:

```bash
python3 -m json.tool "$RUN/preparation.json"
less "$RUN/amber/tleap.log"
```

Proceed only if preparation is successful and parameters and warnings have been reviewed:

```bash
python3 -m dynemol_agent.liquid_workflow relax --output "$RUN" --launcher "$LAUNCHER"
python3 -m dynemol_agent.visualization "$RUN/relaxation"
python3 -m dynemol_agent.liquid_workflow relax-internal-T --output "$RUN" \
    --launcher "$LAUNCHER" --dry-run
python3 -m dynemol_agent.liquid_workflow relax-internal-T --output "$RUN" --launcher "$LAUNCHER"
python3 -m dynemol_agent.liquid_workflow thermalize --output "$RUN" \
    --launcher "$LAUNCHER" --dry-run
```

The thermalization dry run checks the proposed pilot preparation without running MD or creating the real thermalization output. Launch only after reviewing Stage B and the dry-run report:

```bash
set -o pipefail
python3 -u -m dynemol_agent.liquid_workflow thermalize --output "$RUN" \
    --launcher "$LAUNCHER" 2>&1 | tee "$RUN/thermalization.log"
```

Review the result (these files appear after the applicable workflow finishes):

```bash
python3 -m json.tool "$RUN/thermalization/final_decision.json"
python3 -m dynemol_agent.visualization "$RUN/thermalization"
ls "$RUN/production_input"       # present only if the production check passed (§7.4)
```

**One command.** `liquid_workflow run-all` runs the four phases in order and records each phase (start, end, status, error) in `RUN/pipeline.json`:

```bash
set -o pipefail
python3 -u -m dynemol_agent.liquid_workflow run-all \
    --smiles 'Clc1ccccc1' --residue CLB --formula C6H5Cl \
    --count 100 --density 1.098 --output "$RUN" \
    --launcher "$LAUNCHER" 2>&1 | tee "$RUN.run-all.log"
```

Rerunning the same command resumes: finished phases are skipped (an existing preparation must match `--smiles` (compared as canonical SMILES), `--residue`, `--count` and `--density`; the preparation arguments may then be omitted), while a phase directory left unfinished by a failure or interruption stops the pipeline with a message instead of being overwritten. `--stop-after {prepare,relax,relax-internal-T}` pauses for inspection; `--skip-relax-internal-T` thermalizes directly from `stage_04_stabilize`; `--no-warm-start` lets Dynemol generate the stage_01 velocities. Packing options are `--packing-tolerance`/`--packing-seed`; reset options are `--cycle-ps`, `--max-cycles`, `--internal-tolerance` and `--internal-seed`. The command ends with a summary of MD time per phase, the thermalization decision and the production input directory (§7.4), if written. The step-by-step commands above remain available and are preferable when each phase must be reviewed before the next starts.

Observed with this sequence (rigid-molecule barostat, warm start not yet in use): chlorobenzene, cyclohexane and DMSO (Tests 44–46) all passed screening at the end of the 20 ps pilot, with 38.5–40.5 ps of MD in total.

### 4.2 A framework: CTF-2 monolayer

A covalent triazine framework from a cell file (here a single layer in a 30 Å cell; chapter 10 explains every step):

```bash
RUN=simulations/ctf2_mono
dynemol-agent prepare-framework CTF-2-monolayer.xyz --recharge 2 \
    --output "$RUN" --launcher "$LAUNCHER" | tee "$RUN.prepare.log"
python3 -m json.tool "$RUN/preparation.json" | less
```

Check the console report as described in §10.10: the charge residual within the limit, the second recharge changing no charge by more than about 0.001 e, the input-geometry line, the bond-length check and the estimated terms. Then relax and thermalize at the fixed cell:

```bash
set -o pipefail
python3 -u -m dynemol_agent.liquid_workflow run-all --output "$RUN" \
    --launcher "$LAUNCHER" 2>&1 | tee "$RUN.run-all.log"
```

Observed: the 240-atom monolayer needed one fragment (96 atoms, converged at its second shell level) and two relax-and-recharge passes; the second pass changed no charge by more than 0.0005 e.

## 5. Liquids and solutions: preparation and force fields

### 5.1 Mode 1 input: SMILES

Mode 1 starts from the SMILES of one neutral, connected molecule (`--smiles`, quoted in the shell). Use a three-character uppercase residue identifier beginning with a letter and followed by two uppercase letters or digits, not `HOH` (reserved for Dynemol's dissociative water). Check stereochemistry and the intended tautomer/protonation state in the SMILES itself. The preparation uses GAFF2, AM1-BCC charges, net charge zero and multiplicity one. Charged species, radicals, mixtures and solutions, user-supplied structures, and published models such as TIP3P water use Mode 2 (§5.6).

Inside `prepare`, RDKit adds explicit hydrogens, embeds the molecule (ETKDGv3, seeded by `--seed`) and optimizes it with MMFF94; the PDB and SDF are written to `RUN/templates/`, the canonical SMILES, RDKit version and method are recorded in `preparation.json`, and the console shows one line such as `CLB  from SMILES: C6H5Cl, Clc1ccccc1, ETKDGv3 + MMFF94`. MMFF94 only provides the starting geometry; the MD force field is GAFF2. An unreadable SMILES, several fragments, a formal charge, or a failed embedding/optimization stops before AmberTools runs.

### 5.2 Preparation command reference

| Option | Meaning / default |
|---|---|
| `--smiles` | Required SMILES of one neutral molecule |
| `--output` | Required new simulation directory |
| `--residue` | Required residue identifier |
| `--density` | Required starting density in g/cm³ |
| `--count` | Molecule count; 100 |
| `--temperature` | K; 300 |
| `--pressure` | atm; 1 |
| `--tolerance` | Minimum intermolecular packing separation in Å; 2 |
| `--seed` | RDKit embedding and Packmol seed; 12345 |
| `--formula` | Optional composition check of the SMILES (e.g. `C6H5Cl`) |
| `--frcmod` | Explicit supplementary parameters; repeat in load order |
| `--cutoff` | `cutoff_radius` in Å (Mode 1 and Mode 2); 10 |
| `--damping-wolf` | `damping_Wolf` (Wolf damping α) in 1/Å (Mode 1 and Mode 2); 0.25 |

Temperature and pressure are written to the card and used as screening targets; only 300 K and 1 atm have been tested. The molecule count must be between 2 and 9,999 and the packing seed between 1 and 2,147,483,647. The cubic box side is calculated as `(N M 10^24 / (rho N_A))^(1/3)` Å, with molar mass M in g/mol and density rho in g/cm³. The code rounds the side to 0.001 Å and requires 2·R_c < side < 100 Å (the cutoff must stay below half the box; reader limitation), i.e. 20 Å with the default 10 Å cutoff. Total atom count must fit the PDB serial field (≤99,999). Initial packing density is not an experimental prediction.

`--cutoff` and `--damping-wolf` are written to the card once, at preparation; relaxation, `relax-internal-T`, thermalization and the production input inherit them, and `preparation.json` records them (`cutoff_radius_A`, `damping_wolf_per_A`). Dynemol's Wolf electrostatics keeps the damped part erfc(αr)/r and drops the rest, so a larger α discards more electrostatics; the preparation prints α·R_c and erfc(α·R_c) for the record. The density obtained depends on these settings and on the force field; their choice is not automated.

### 5.3 Parameterization sequence

1. Build the starting geometry from SMILES (RDKit, §5.1) and sanitize it for Antechamber (element symbols and atom names must not be confused with GAFF types).
2. Generate GAFF2 MOL2 and supplementary parameters using Antechamber and parmchk2. The charge-normalization routine corrects small numerical net-charge residuals and records the operation; it is not a substitute for valid electronic-state specification.
3. Load GAFF2, the generated frcmod, and explicit user overrides in LEaP; produce Amber prmtop/inpcrd. Inspect warnings even when LEaP reports zero errors. `ATTN` parameter flags stop preparation.
4. Read topology using ParmEd; validate composition, masses, charge, residue identity and atom count. Export Dynemol PSF, PRM and a typed PDB template.
5. Pack identical molecules with periodic Packmol packing; convert to Dynemol PDB formatting; validate molecule identity, atom order, coordinates and minimum-image separation.
6. Write and validate the MD card and save SHA-256 hashes and provenance in `preparation.json`.

### 5.4 Explicit force-field overrides

For a molecule requiring independently validated additional parameters, use the repeatable `--frcmod` option. For example, a fresh DMSO preparation can use:

```bash
python3 -m dynemol_agent.liquid_workflow prepare --smiles 'CS(C)=O' \
    --residue DMS --formula C2H6OS --density 1.0955 \
    --frcmod overrides/DMS.frcmod --output simulations/dms_tutorial
```

The override is copied into the run and hashed; the agent does not invent parameters to resolve conflicts. Conflicting bonded parameters for identical canonical atom types cannot be represented in the existing type-based Dynemol mapping. Inspect the original topology and parameter provenance instead of silently averaging terms or disabling validation.

### 5.5 Proper and improper torsions

Periodic Amber impropers are exported separately from proper dihedrals (`!NIMPHI` versus `!NPHI`). The converter accounts for the GAFF reader's ordering permutation and distinct parameter-matching symmetry. The supported improper scope is nonnegative finite force constants, positive integral periodicities, phases within 0.001° of multiples of 180°, and at most five terms. Harmonic impropers, CMAP, Urey–Bradley and additional unsupported terms are rejected. Proper 1–4 scaling is checked separately; impropers do not define scaled 1–4 pairs. See [improper export notes](improper_export.md) and [known issues](known_issues.md), especially DYN-001 on explicit 1–4 LJ parameters. Do not claim unrestricted Amber equivalence.

### 5.6 Mode 2: user structures with a Dynemol-ready force field

For mixtures, solutions, ions and published models, supply the force field in Dynemol format, one `input.prm` and one `RES.psf` per species in one directory, and optionally one single-molecule PDB per species. Nothing is parameterized or changed: AmberTools is not used, and RDKit only builds coordinates for a species given without a PDB (§5.6a).

```bash
dynemol-agent run-all --dynemol-ff FFDIR \
    --component RES1 RES1.pdb N1 \
    --component RES2 N2 \
    [--center RES1] --density RHO [--cutoff RC --damping-wolf ALPHA] --output RUN \
    --launcher "$LAUNCHER" 2>&1 | tee RUN.run-all.log
```

`prepare` takes the same options. `--component RES [PDB] COUNT` is repeated once per species, in the order the species appear in `input.pdb` and in the card. `--center RES` fixes a component with count 1 at the box centre (Packmol `center`/`fixed`), for example a solute. `--density` is the density of the whole system and sets the cubic box. `--smiles`, `--residue`, `--frcmod` and `--formula` belong to Mode 1 and are rejected with `--dynemol-ff`.

**Structure requirements.** Each PDB holds one molecule in fixed PDB columns, with the atoms in the order of its PSF. Every atom record carries its atom type in columns 13–16 (the PSF type) and its chemical symbol in columns 77–78. Coordinates are read from columns 31–54. Extra fields after column 78 are ignored.

Before packing, the agent checks, and stops with a message naming the file, the atoms and the fix:

- **Each structure:** one molecule; coordinates in columns 31–54 (a shifted record is reported as such); chemical symbols present; atom count and atom types equal to the PSF in order; chemical symbols agree with the PSF masses within 0.1 g/mol (Dynemol uses elemental masses, the agent's temperatures use PSF masses).
- **Parameter coverage:** `input.prm` has a mass and Lennard-Jones parameters for every atom type, and parameters for every bond, angle, proper dihedral (wildcard `X` allowed) and improper listed in the PSFs. Dynemol gives an unmatched torsion zero force constant without an error, so missing terms are listed here; the agent never supplies them.
- **One definition per type:** a mass, nonbonded (LJ/Buckingham) type, bond, angle or special pair defined twice with *different* values stops preparation, with the line numbers. Dynemol would silently use one of the definitions for every molecule carrying that type (for example GAFF2 `HC` on a solute and a solvent model's `HC` in one file); give each parameter set its own type name in the PSF, PDB and `input.prm`. Identical repeats only print a note. Dihedrals and impropers may repeat legitimately (several Fourier terms) and are not compared.
- **Charge and box:** the system is neutral (Wolf electrostatics), and the box is between 2·R_c and 100 Å, so the cutoff (`--cutoff`, default 10 Å) stays below half the box.

Nothing is created until these checks pass. If Packmol then fails, its own error lines are shown and its log is kept in `RUN/packing/`; remove the run directory before retrying.

The run directory has the Mode 1 layout (`forcefield/` holds the copied `input.prm` and PSFs; `templates/` the normalized single-molecule PDBs given to Packmol), and `preparation.json` lists the species (`species`, `forcefield_files`, `center`). Relaxation, `relax-internal-T`, thermalization and the production input run unchanged. With mixtures, the thermostat and barostat mode follows Dynemol's rule `nint(max N_of_atoms / N_of_molecules)`; for a solute in many solvent molecules this is the molecular mode.

### 5.6a Species without a structure file

`--component RES COUNT` (no PDB) builds the molecule from `RES.psf`:

- **elements** from the PSF masses (nearest standard atomic weight, within 0.1 g/mol);
- **connectivity** from the PSF bonds, and **bond orders** perceived from connectivity and the net charge (the PSF charges rounded to an integer) with RDKit, so a nitrile comes out as C≡N without SMILES;
- **coordinates** from ETKDG embedding, then MMFF94 (or UFF when MMFF has no parameters).

The PDB keeps the PSF atom order and types and goes through the same checks as a supplied one; it is saved as `templates/RES.pdb`, and `preparation.json` records the source, formula, SMILES, bond orders and optimizer for the species. Only the starting shape comes from RDKit: the force field is unchanged, and the relaxation stages bring the molecule to the model's geometry. The console shows one line per built species, for example `ACN  geometry built from ACN.psf: C2H3N, CC#N, MMFF94`.

The agent stops and asks for a PDB when the PSF has no bonds (e.g. dissociative water), when the bonds form more than one fragment, when a mass is not an element (united atoms, modified hydrogen masses), or when bond orders cannot be assigned or disagree with the net charge.

### 5.6b Supplied system structure (`--structure`)

When a complete starting structure already exists (for example a frame from an earlier Dynemol run, or a host–guest complex placed by hand in solvent), give it instead of components:

```bash
dynemol-agent run-all --dynemol-ff inpts --structure inpts/input.pdb \
    [--dwff-type spc_like] [--cutoff RC --damping-wolf ALPHA] --output RUN --launcher "$LAUNCHER"
```

- The file needs a `CRYST1` record (rectangular box), PSF atom types in columns 13–16 and element symbols in 77–78. A molecule is a run of atoms with the same residue name and number; the species are the residue names in order of first appearance, and the molecules of each species must be consecutive (as Dynemol's card lists them).
- Each species is checked on its first molecule exactly like a supplied single-molecule PDB (types, elements against PSF masses, parameter coverage, charge); every other molecule must repeat the same atom types and elements.
- Nothing is packed: species, counts and box come from the file, `--density` is not used (the realized density is reported), and `--component` is optional (if given, it must match the file). The box must exceed twice the cutoff on every side.
- The structure is rewritten in Dynemol's format as `RUN/input.pdb`; the overlap guard is 1.0 Å (an equilibrated liquid has hydrogen-bond contacts near 1.6 Å). `preparation.json` records the source file and its SHA-256, and `run-all` resumes only with the same file.

### 5.7 Dissociative water (Dynemol DWFF)

Dynemol switches on its dissociative water force field for a species named `HOH`; the model is chosen by `use_DWFF_type` in the card (`DIFFUSE`, Mahadevan and Garofalini 2007; `SPC_like`, Wiedemair and Hofer 2017; `QMMM`). The agent therefore accepts the residue `HOH` only with `--dwff-type`, which writes that card line:

```bash
dynemol-agent run-all --dynemol-ff FFDIR --component HOH HOH.pdb 400 --dwff-type diffuse \
    --density 0.997 --cutoff 10.5 --damping-wolf 0.3 --output RUN --launcher "$LAUNCHER"
```

Checks added for `HOH` (from Dynemol's source: `namd2mdflex.f`, `DWFF_Build.f`, `f_DWFF.f`):

- atom types OX, HX, HX (any order) and no bonds, angles, dihedrals or impropers in `HOH.psf`: the DWFF two-body term acts on every OX/HX pair, intramolecular ones included, and its three-body term replaces the H–O–H angle, so harmonic terms would count twice;
- `SPECIALPAIRS` in `input.prm` declares `OX HX DWFF`, `OX OX DWFF` and `HX HX DWFF` (without them Dynemol never applies the model);
- the PSF charges of OX and HX are replaced by the model's (neutral molecule), so the net-charge check counts HOH as neutral.

Consequences downstream:

- **Thermostat (pure DWFF water).** Dynemol uses the atomic thermostat when every molecule is DWFF (`Berendsen.f`). `relax-internal-T` is then recorded as `not_required` and skipped; thermalization screens the (atomic) temperature, pressure, density and potential energy, and the internal-temperature criterion does not apply.
- **Mixtures with ordinary molecules (thermal groups).** With DWFF water and other species together (e.g. HOH + ACN), Dynemol keeps the molecular thermostat and treats every DWFF atom as a *thermal group* of its own, while each ordinary molecule is one group (its centre of mass). The same groups are used for the thermostat, the kinetic part of the pressure, the virial (group-centre separations) and the barostat scaling (DWFF atoms scaled individually, other molecules rigidly), so the pressure is consistent: DWFF forces act between groups and enter the virial in full, bonded forces of ordinary molecules act within a group and do not. `thermal_metadata.dat` reports `thermal_groups` and `dwff_atom_groups`, and `temperature_dof = 3 × thermal_groups`. The agent uses the same groups: the warm start and `relax-internal-T` split velocities by group (water atoms have no internal part and keep their velocities), and the internal temperature is that of the ordinary molecules only. Requires a Dynemol build with the thermal-group changes in `Berendsen.f`, `barostat.f` and `MM_forces/f_inter_nonbonding.f`; with an older build the mixture's pressure is inconsistent (atomic kinetic energy against a molecular virial).
- **Proton transfer.** When a proton changes oxygen, Dynemol gives it the residue number of its new oxygen. For DWFF runs the continuation, run validation and production-input checks compare atom serial, type, residue name and fragment, not residue numbers, and every continuation keeps the original residue numbering (one OX and two HX per molecule, as in the card) with the final-frame coordinates; Dynemol reassigns protons to their nearest oxygen itself.

## 6. Liquids: preliminary relaxation

`python3 -m dynemol_agent.liquid_workflow relax --output RUN` verifies the preparation hashes and executes four sequential stages with a Berendsen thermostat/barostat. The prescribed settings are specific to this prototype and are not universal optimum couplings.

| Stage | Duration (ps) | Steps | dt (fs) | Thermal coupling (ps) | Pressure coupling (ps) |
|---|---:|---:|---:|---:|---:|
| `stage_01_quench` | 0.01 | 1,000 | 0.01 | 0.00005 | 0.00005 |
| `stage_02_relaxation` | 1 | 20,000 | 0.05 | 0.001 | 0.001 |
| `stage_03_density` | 10 | 100,000 | 0.1 | 0.01 | 0.0005 |
| `stage_04_stabilize` | 5 | 50,000 | 0.1 | 0.01 | 0.005 |
| Total | 16.01 | 171,000 | varies | — | — |

The log and frame strides are 100 and 1,000 integration steps. The time step is `1000*(t_f-t_i)/n_t` in fs when card times are in ps. Each stage has its own card, input structure, force-field files and outputs. The first starts from PDB coordinates; subsequent managed stages require the full-precision checkpoint and velocities. Execution validation precedes progression. The preparation card uses PBC, a 10 Å cutoff, Wolf damping 0.25, GAFF input and fully flexible species. See the engine guide for native syntax.

A successful preliminary workflow means all four segments passed execution validation, not that the liquid has reached equilibrium. Very short quench segments and aggressive coupling are preparatory measures, not production settings. Inspect intermolecular contacts, temperatures, density, pressure, energy and structural integrity before proceeding. After each stage the workflow prints the centre-of-mass, internal and atomic temperatures (final value and tail mean).

**Warm start (default).** Before `stage_01_quench`, `relax` writes `RUN/warm_start/velocity_MM.inpt` and `warm_start.json` and runs the first stage with `read_velocities = true`. The velocities are an atomic Maxwell–Boltzmann draw at the run temperature, split into molecular centre-of-mass and relative parts: the centre-of-mass part has zero total momentum and is scaled to (3M−3)k<sub>B</sub>T/2, the relative part to (3N−3M)k<sub>B</sub>T/2 (seed 20261212). Without it, Dynemol's generated velocities left the internal temperature at 13–46 K at the start of relaxation (Tests 43–45), and the molecular thermostat cannot supply internal energy; `relax-internal-T` then needed 6–9 cycles. A rerun of `relax` after a failure reuses the recorded file after checking its hash. `--no-warm-start` (on `relax` and `run-all`) restores Dynemol-generated velocities.

### 6.1 Internal-temperature relaxation (`relax-internal-T`)

For molecular liquids Dynemol selects the molecular Berendsen thermostat, which rescales only centre-of-mass velocities. Kinetic energy in intramolecular motion (rotation and vibration) is neither removed nor supplied by the thermostat; it changes only through slow intra-/intermolecular energy transfer (time constant about 50–70 ps in Tests 40/41). Any internal excess or deficit left by preliminary relaxation therefore dominates thermalization time.

`python3 -m dynemol_agent.liquid_workflow relax-internal-T --output RUN` runs between `relax` and `thermalize` and corrects this directly (`dynemol_agent/relax_internal_T.py`). Each cycle:

1. prepares a normal binary continuation of the previous run (stage_04 card unchanged: 0.1 fs, 0.01 ps thermal and 0.005 ps pressure coupling);
2. rewrites `velocity_MM.inpt`: keeps every molecular centre-of-mass velocity, redraws motion relative to each centre of mass from a Maxwell–Boltzmann distribution at the bath temperature, removes each molecule's drawn net momentum and scales the result to exactly (3N−3M)k<sub>B</sub>T/2 (coordinates are not modified);
3. runs 0.5 ps; vibrational potential and kinetic energy re-equipartition within about 10 fs, so the remaining internal excess or deficit roughly halves per cycle;
4. stops when the tail-mean internal temperature is within the tolerance of the target.

| Option | Default | Meaning |
|---|---:|---|
| `--cycle-ps` | 0.5 | Cycle duration; must be a whole number of steps and a multiple of the log/frame strides |
| `--max-cycles` | 10 | Upper limit; status `max_cycles` if reached (thermalization proceeds with a warning) |
| `--tolerance` | 3 K | Accept when \|tail-mean internal T − target\| ≤ tolerance; a residual of a few kelvin appears as drift in the 20 ps thermalization pilot (5 K limit) |
| `--seed` | 20261211 | Random stream; cycle *n* uses `[seed, n]` |
| `--dry-run` | — | Validate source, topology and the first reset in a temporary directory; no MD |

Requirements: a managed binary endpoint (`sandbox.trunk/coords.out`), molecular thermostat, fully flexible species, and one PSF per species (masses are read from the `!NATOM` section). If the relaxation endpoint is already within tolerance the stage records `not_required` and runs no MD. Outputs go to `RUN/relax_internal_T/` (`workflow_history.json`, `final.json`, `cycle_NN/`); each cycle stores `sandbox.trunk/relax_internal_T.json` (temperatures before/after, seed, checksums) and `sandbox.trunk/velocity_MM.source` (velocities before the reset). The stage is optional: without it, `thermalize` starts from `stage_04_stabilize` and prints a note.

Observed (chlorobenzene, 100 molecules, 10 K tolerance at the time): Test 42 (atom-scaling barostat) entered at 717 K internal and converged in 8 cycles (4 ps). Test 43 (rigid-molecule barostat, §6.2) entered cold, at 160 K, and converged in 5 cycles (2.5 ps): 160 → 223 → 266 → 280 → 289 → 292 K (tail means). In both tests thermalization passed screening after 30 ps (pilot plus one 10 ps segment). In Test 43 the pilot failed only on internal-temperature drift: block means rose from 293.9 to 298.3 K across the 20 ps window (6.0 K drift against the 5 K limit; 1.0 K over its last 10 ps) as the remaining 8 K deficit recovered. The default tolerance is therefore 3 K.

### 6.2 Engine requirement: rigid-molecule barostat

In inter (molecular) barostat mode the pressure is built from the molecular virial, so the Berendsen box scaling must move molecular centres of mass rigidly. The original `barostat.f` scaled every atomic coordinate, stretching or compressing all bonds by the box strain at each step. During the aggressive early relaxation stages this injected large intramolecular energy (Test 42: internal temperature 75 → 1,916 K in `stage_01_quench`; 737 K at the end of `stage_04`) and left strained geometries that slowed density relaxation.

The revised `barostat.f` translates each non-DWFF molecule rigidly in inter mode (centre of mass computed with minimum-image unwrapping relative to the molecule's first atom; atoms rebuilt from unwrapped positions before wrapping into the new box) and keeps atomic scaling in intra mode and for DWFF molecules. It also stops with an explicit error when the scaling factor would be nonpositive instead of producing NaN. With it, Test 43 never exceeded 251 K internal during relaxation and reached a density of 1.110 g/cm³ by `stage_04` (Test 42: 1.075). Use an engine build that includes this change for liquid preparation.

## 7. Liquids: thermalization

### 7.1 Procedure

`liquid_workflow thermalize` (module `dynemol_agent/thermalization.py`) starts from the last `relax_internal_T` cycle when that stage has finished (`converged`, `not_required` or `max_cycles`), refuses a `relax_internal_T` directory without `final.json`, and otherwise starts from `stage_04_stabilize`. Every segment is a binary continuation of the previous one with the same Berendsen NPT card; only timing and coupling change. Targets (temperature, pressure) come from the card.

| Phase | Duration | Time step | Thermal / pressure coupling | Repeats |
|---|---:|---:|---:|---|
| `stage_00_pilot` | 20 ps | 0.2 fs | 0.1 / 0.05 ps | once |
| `stage_NN_extension` | 10 ps | 0.2 fs | 0.1 / 0.05 ps | until the trailing 20 ps window passes or the 120 ps budget (pilot included) is used |
| `production_check` | 10 ps | 0.2 fs | 0.1 / 0.1 ps | once, after a pass |

Log and frame strides are 100 and 1,000 steps. After each pilot or extension, the trailing 20 ps window (across segment boundaries) is screened with the criteria of §8.2. When it fails, the log names the failing criteria and, for a failing temperature, the time to reach the target at its current linear rate (or that it is not approaching the target). This estimate is informative only.

### 7.1a Noise-aware drift test and trial options

**Drift test (default).** Every screened drift (temperatures, density, potential energy), in thermalization and in the production check, passes if it is within its fixed limit, or, if beyond it, when it is within `drift_significance` (default 2) standard errors of the drift estimate and below three times the limit. The drift's standard error is computed from the scatter of the five block means about the fitted line: σ_drift = s_res·span/√Σ(x−x̄)², with s_res the residual standard deviation (3 degrees of freedom). Using residuals keeps a steady trend from being counted as noise. With five blocks, 2σ corresponds to about 86% confidence (Student t, 3 degrees of freedom). The mean tests and the 2 SE precision tests are unchanged. `--drift-significance 0` restores the fixed-limit test; the setting is recorded under `settings` in `config.json` and `final_decision.json`.

The test assumes that block means are independent around the trend. Fluctuations slower than a block look like a trend inside a single window and are still reported as drift.

**Internal temperature (molecular thermostat mode): consistency check, mean only.** The thermostat acts only on molecular centres of mass; the internal temperature follows through intramolecular–intermolecular energy exchange. In a finite system with slow exchange it wanders: flexible water (400 molecules) moved by ±5–8 K between 10–20 ps windows around a long-run mean near 300 K, at both 0.2 and 0.1 fs. Large offsets are removed beforehand by `relax-internal-T` (§6.1). The internal temperature therefore has no drift and no separate precision test; its window mean must satisfy |mean − target| ≤ max(5 K, 2 SE), with the widened tolerance capped at 10 K. SE is the larger of the block estimate and the estimate from the integrated autocorrelation time of the whole window (`acf_se`), so slow wander widens the tolerance only as far as the data show it. A real relaxation of the internal energy keeps the mean away from the target and still fails.

*In the production check* the internal temperature is judged together with the thermalization window, because 10 ps is shorter than its slow swings (test54, water–acetonitrile: the first 10 ps check read 293.5 K against window means of 296–298 K). Three tests:

- **mean:** the time-weighted mean of the window and the check (20 + 10 = 30 ps) within max(5 K, 2 SE of that mean), capped at 10 K;
- **guard:** the check's own mean within 10 K of the target, so a real jump is not averaged away;
- **drift:** the drift within the check against the 5 K internal-temperature drift limit, passing if within 2σ of its noise (as for the other drifts), so a steady loss or gain during the check fails.

The console row shows the 30 ps mean and, after the result, the check's own mean; the figure's band is labelled accordingly. Thermalization windows (pilot and extensions) keep the mean-only rule.

**Trial options (not yet defaults)** on `thermalize` and `run-all`:

| Option | Effect |
|---|---|
| `--extension-dt FS` | Time step of the 10 ps extensions (default 0.2 fs). The duration stays 10 ps, so 0.1 fs gives 100,000 steps; log and frame strides are scaled (200 and 2,000 at 0.1 fs) so the samples stay 0.02 ps apart, as in the pilot |
| `--extension-tau-p PS` | Pressure relaxation time of the extensions (default 0.05 ps); the pilot keeps 0.05 ps |

The figure of each production check shows σ_drift as a shaded ± 2σ range around the drift line.

### 7.1b Console report

Each assessment window is printed as one table:

```
  stage_01_extension  |  ends at 30 ps, window 10-30 ps  |  continue (T internal: drift)
                           mean      target      2 SE      drift  2σ noise   limit   result
    T COM (K)             300.1     300 ± 5       0.7       +0.5       2.3       5   ok
    T internal (K)        303.8     300 ± 5       2.6       -5.8       5.3       5   FAIL: drift
    pressure (atm)        0.860     1 ± 0.5     0.063          -         -       -   ok
    density (g/cm3)      1.0783           -    0.061%    +0.171%    0.025%    0.5%   ok
    E pot (eV/mol)      -2.1577           -    0.0010    +0.0005    0.0006    0.02   ok
```

`mean` is compared with `target` (temperatures and pressure; for the internal temperature `target` shows the tolerance actually used); `2 SE` must not exceed the limit of the mean (density and energy: the drift limit); `drift` must not exceed `limit`, or, when it does, must be within `2σ noise` and below three times the limit (`ok (drift within noise)`). Density is relative to its mean and potential energy is per molecule. The result names the failing tests (`mean`, `precision`, `drift`). The production check adds its shifts from the thermalization window and the figure path; a `Result` block and, at the end of `run-all`, a `summary` block close the output. Every number is also in `final_decision.json` (`assessment.details` holds each sub-test with its value, limit and outcome).

### 7.1c Resuming an interrupted thermalization

If thermalization stops before `final_decision.json` is written (an analysis error, a killed job), rerunning `thermalize` or `run-all` with the same options resumes it: every segment whose MD finished and validates is assessed again from its files, never rerun; the first unfinished segment must be removed (the message names it). The options and source must equal those in `thermalization/config.json`, otherwise the agent refuses and asks to rerun with the same options or move the directory aside.

### 7.2 Production-coupling check

After a pass, one 10 ps segment (50,000 steps) runs at the production settings (0.2 fs, 0.1 ps thermal and pressure coupling). It is screened on its own 10 ps window (five 2 ps blocks) and each observable's mean is compared with the passing thermalization window (shift ± combined 2 SE). The check reports; it never changes the run. If it passes, `last_directory` in `final_decision.json` is the check segment and the production input is written (§7.4); if it fails, `last_directory` remains the thermalized segment, the failing criteria are printed for review and no production input is written. `--no-production-check` (on `thermalize` and `run-all`) skips it.

Each check writes `production_check.png` in its directory: one panel per screened quantity (COM and internal temperature, density, pressure, potential energy per molecule) with the logged samples, the five block means and fitted drift, the check mean ± 2 SE, the acceptance band of the criterion (target ± limit for the temperatures and pressure; mean ± drift limit for density and potential energy; the limits apply to the mean and to the drift, not to single samples) and the mean of the thermalization window. Each panel title gives PASS/FAIL and the numbers judged.

To repeat the check from the thermalized state, without repeating thermalization:

```bash
dynemol-agent production-check --output RUN [--extend PS] [--damping-wolf ALPHA] [--cutoff RC] --launcher "$LAUNCHER"
```

It runs `thermalization/production_check_NN` (NN = 02, 03, …) from `thermalized_directory`, with the same 10 ps production settings; `--damping-wolf` and `--cutoff` change the electrostatics for the check and therefore for the production input written from it (the cutoff must stay below half the current box). `final_decision.json` takes the new result as `production_check` and keeps the earlier ones under `earlier_production_checks`. If the check passes and `RUN/production_input/` does not exist, the production input is written. A check run with changed electrostatics tests the thermalized state under the new settings; its shifts against the thermalization window then include the effect of the change.

`--extend PS` first continues the thermalization by PS ps (a multiple of 10) in further `stage_NN_extension` segments with the extension settings, starting from `thermalized_directory`. The trailing 20 ps window is screened again after each extension. If it still passes, the extended end becomes `thermalized_directory` and the check runs from there (its shifts are then against the new window); if it no longer passes, no check is run and `final_decision.json` records the failing window. Use it when the check suggests that slow quantities (structure, internal temperature) are still settling. The extension is recorded under `extensions_after_thermalization`.

### 7.3 Final decision

| `decision.action` | Meaning | User response |
|---|---|---|
| `passes_screening` | The trailing 20 ps window passed all criteria | Review the production check and physical observables before production |
| `stop_budget` | 120 ps used without a pass | Inspect the failing criteria and time series; extend only if justified (a new thermalization from the last segment) |

A validation failure (launcher, numerical or thermal-description error) stops the workflow with an exception, records the stage as failed in `workflow_history.json` and writes `failure.json`. `--dry-run` prepares the pilot in a temporary directory and prints the plan without running MD.

### 7.4 Production input

When thermalization passed **and** the production check passed, `thermalize` (and `run-all`) writes `RUN/production_input/`, the complete input of a production run. The agent never runs production: run Dynemol in that directory yourself.

| File | Content |
|---|---|
| `card.inpt` | The production-check card: NPT, Berendsen, dt 0.2 fs, τ_T = τ_P = 0.1 ps, `read_velocities = true`. Length (10 ps), `MM_log_step` and `MM_frame_step` are those of the check: **adjust `t_f`, `n_t` and the output steps before running** |
| `input.pdb` | Final frame of the check: the prepared atom records (reliable element fields) with the final coordinates and the final (post-NPT) CRYST1 box |
| `velocity_MM.inpt` | Velocities at the same instant (the check's `velocity_MM.out`) |
| `input.prm`, `RES.psf` | Force field |
| `production.json` | Provenance (not read by Dynemol): source directory and time, box, card summary, the check's mean ± 2 SE per observable, SHA-256 of every file |

Before writing, the agent checks that the last frame is the last integration step (coordinates and velocities belong to the same instant), that atom identity and order match the topology, and that the card, structure and velocities pass validation. Coordinates come from PDB (0.001 Å precision); the velocities are exact.

Nothing is written if thermalization stopped on its budget, the check failed, or the check was skipped (`--no-production-check`); the reason is printed and thermalization itself still completes. `liquid_workflow production-input --output RUN` writes the directory again (for example after deleting it); it never overwrites an existing one.

## 8. Liquids: physical and statistical assessment

### 8.1 Kinetic temperature and equipartition

The thermal description is read from the engine's `log.trunk/thermal_metadata.dat`: thermostat algorithm and type, active atoms and molecules, thermostat and atomic degrees of freedom. In a molecular thermostat, the reported thermostat temperature corresponds to center-of-mass motion, not necessarily all atomic motion. If the metadata and active kinetic energy are verified, the agent reconstructs temperatures from equipartition:

- `T_atomic = 2 K_atomic / (f_atomic k_B)`.
- `K_com = f_com k_B T_com / 2`.
- `K_internal = K_atomic - K_com`.
- `T_internal = 2 K_internal / ((f_atomic - f_com) k_B)` when the internal degrees of freedom are positive.

For a fully flexible unconstrained system with N atoms and M molecules (or thermal groups), `f_atomic = 3N − c` and `f_com = 3M − c`, where `c` is the `conserved_dof` that Dynemol reports: 3 for the total linear momentum when every atom is flexible, plus rotations for the atomic thermostat where periodicity allows them (3 for an isolated system, 1 for a system periodic along one axis), and 0 with frozen atoms. Dynemol removes the centre-of-mass velocity of `velocity_MM.inpt` at start, so those modes carry no kinetic energy. The internal degrees of freedom stay `3N − 3M`, since the conserved modes belong to the motion of the whole system's centre of mass. Runs from Dynemol builds that do not report `conserved_dof` are read with `c = 0`. The internal quantity includes rotational and vibrational motion. Use the effective degrees of freedom reported by the engine, not a guessed constraint correction. Atomic thermostats require consistency of reported and reconstructed temperatures. Missing or unverified thermal metadata prevents an authoritative screening pass. Legacy analysis is explicitly distinguishable from a fully verified result.

### 8.2 Conventional screening

The code uses equal-size nonoverlapping blocks, block means, estimated standard errors and linear drift across block centers. The default stage assessment uses the last half of the stage, five blocks and at least 1 ps per block; rolling assessment combines compatible raw observations across segments in a trailing window (20 ps for thermalization, 10 ps for the production check). Do not treat individual MD samples as independent.

| Observable / check | Default requirement |
|---|---|
| Numerical and thermal description | Verified |
| Adequate statistical duration | At least 1 ps per block |
| Thermostat temperature | Absolute mean error ≤5 K, absolute drift ≤5 K, twice block SE ≤5 K |
| Internal temperature (when required) | Same limits as thermostat temperature |
| Density | Absolute relative drift and twice relative block SE each ≤0.005 |
| Pressure | Absolute mean error ≤0.5 atm and twice block SE ≤0.5 atm |
| Potential energy | Absolute drift and twice block SE each ≤0.02 eV per molecule |
| Atomic temperature consistency | 0.1 K tolerance where applicable |

Density is screened for stationarity and uncertainty, not agreement with the initial reference density. These tests are conservative operational criteria, not formal proofs of equilibrium or independently calibrated confidence intervals. A passed screen does not exclude slow conformational or structural relaxation. The Berendsen method is useful for relaxation but does not generate exact canonical/isothermal-isobaric fluctuation statistics; choose an appropriate production ensemble for the target observable.

## 9. Analysis and visualization

### 9.1 Raw workflow plots

```bash
python3 -m dynemol_agent.visualization "$RUN/relaxation" --format png --dpi 300
python3 -m dynemol_agent.visualization "$RUN/thermalization" --format png
```

The input is a directory containing `workflow_history.json`, not an arbitrary simulation parent. Figures are saved under its `analysis/` subdirectory; rerunning may replace figures of the same name. Completed stages are plotted with cumulative time and stage boundaries. Missing data may be omitted with warnings. The raw nuclear and thermodynamic logs may have different sample grids; respect those grids. Thermal reconstruction requires verified metadata.

## 10. Periodic frameworks (COFs)

This chapter covers covalent organic frameworks and other periodic covalent solids. It is self-contained: the framework route shares the launcher, the Dynemol checkpoint interface and the error format with liquids, and nothing else. It runs NVT only, uses the atomic thermostat, and screens temperature and potential energy.

### 10.1 Scope and the route at a glance

`prepare-framework` takes one unit cell (a layer with vacuum along c, an AA or slipped stack, or a 3D framework) and writes a Dynemol NVT input at that fixed cell, with GAFF2 parameters and AM1-BCC charges. The cell is kept as given (experimental or DFT), because Dynemol's bonded routines add no virial and the pressure of a bonded solid is not defined; a barostat is never used.

```mermaid
flowchart TD
    S[Unit cell: PDB, CIF or XYZ] --> C[Orthorhombic cell, periodicity, cutoff, supercell]
    C --> F[Capped gas-phase fragment, symmetry classes]
    F --> Q[AM1-BCC single point at the input geometry]
    Q --> T[Types and charges to the cell by class, checks]
    T --> A[Dynemol annealing at 0 K, fixed cell]
    A --> R[Recharge at the relaxed geometry]
    R -->|--recharge N| A
    R --> W[card.inpt, input.pdb, velocities, preparation.json]
    W --> M[run-all: 2 ps relax, 20 ps pilot, 10 ps extensions, production check]
```

Supported: neutral closed-shell frameworks of H, C, N, O, F, P, S, Cl, Br and I whose cell has an orthorhombic supercell (§10.4). Tested on imine, azine, triazine (CTF), β-ketoenamine, nitrile and biaryl linkages, fused aromatic rings, monolayers and stacks (§10.13). Not supported: boron (boronate esters, boroxines), metals, charged frameworks, and oblique cells (§10.14).

### 10.2 Command and options

```bash
dynemol-agent prepare-framework CELL --output RUN [--recharge 2] [--launcher run-dynemol.sh]
dynemol-agent run-all --output RUN --launcher run-dynemol.sh   # NVT route (§10.11)
```

| Option | Meaning / default |
|---|---|
| `CELL` | Required unit cell in one file: PDB with `CRYST1`, CIF, or XYZ with `T_a`/`T_b`/`T_c` lines (§10.3) |
| `--output` | Required new directory |
| `--recharge N` | Relax-and-recharge passes (§10.8); 1. `0`: charges at the input geometry and no Dynemol run |
| `--launcher` | Dynemol launcher script for the annealing; default `$DYNEMOL_AGENT_LAUNCHER`. Not needed with `--recharge 0` |
| `--supercell N …` | Replication of the orthorhombic cell, one number per periodic axis; default: fewest atoms for a 10–12 Å cutoff |
| `--cutoff` | Å; default: the longest the box allows, at most 12 Å; the cell is replicated below 10 Å |
| `--damping-wolf` | Wolf damping α in 1/Å; default 3/cutoff (α·R_c = 3) |
| `--no-cof-parameters` | Do not apply the COF parameter sets (§10.7); use GAFF2/parmchk2 terms only. By default every set in `dynemol_agent/data/cof` is applied to the torsions it matches |
| `--expand-cell PERCENT` | Scale the a and b cell vectors, with the atoms, by PERCENT (between −5 and 5) before anything else. A check for layer waves (§10.14), not a way to change the reference cell; recorded as `cell_expansion_percent` |
| `--temperature` | K; 300 (card target and Maxwell–Boltzmann velocities) |
| `--seed` | Seed of the velocities and of the annealing displacement; printed and recorded |
| `--residue` | Residue name of the framework; `COF` |
| `--debug` | Python traceback for expected failures |

The required programs are antechamber, am1bcc, atomtype, parmchk2 and tleap (AmberTools), and Dynemol unless `--recharge 0`. Unsupported elements stop the command before any of them is looked for (§10.3).

### 10.3 The input structure

The structure comes in **one file** holding coordinates, elements and cell; anything missing stops preparation with a message saying what to add:

| Format | Cell | Atoms | Refused when |
|---|---|---|---|
| PDB | `CRYST1` (a along x, b in the xy plane: the PDB convention) | ATOM/HETATM with elements in columns 77–78 | no `CRYST1`; an atom without an element |
| CIF | `_cell_length_*`, `_cell_angle_*` | `_atom_site_fract_*`; symmetry operations applied | cell or site loop missing; partial occupancy or disorder |
| XYZ | lattice vectors on lines 3–5: `T_a ax ay az`, `T_b …`, `T_c …` | `element x y z`, after the vectors | lines 3–5 not exactly `T_a`, `T_b`, `T_c` with three numbers each; atom count differs from line 1 |

```
72
tb-dd-h: PBE0 geometry
T_a   22.58861885     0.00000000     0.00000000
T_b  -11.30484324    19.54195398     0.00000000
T_c    0.00000000     0.00000000    30.00000000
H     -0.32008763     5.20395021    15.14325810
...
```

`T_a`, `T_b`, `T_c` are the lattice vectors a, b, c in Cartesian components (Å); in a hexagonal cell `T_b` has an x component. The order follows Dynemol's own `xyz.dat` (atom count, comment, cell, atoms). Molecular viewers do not read this layout; `sed '3,5d' cell.xyz` gives a standard XYZ for them. Bonds are always found from the coordinates: `CONECT` records and CIF bond loops are ignored.

Checks on reading:

- **Elements.** Only H, C, N, O, F, P, S, Cl, Br and I (GAFF2 atom types with AM1-BCC corrections). Boron stops at once with a NOTE: GAFF2 has no boron type, AM1-BCC no B–O or B–C corrections, and antechamber cannot assign bond types around boron, so boronate-ester and boroxine COFs need parameters from outside GAFF2, which the agent cannot use yet. Any other element is refused the same way.
- **Duplicates.** Atoms closer than 0.5 Å are refused.
- **Coordination.** When the bond graph shows unusual coordination, the message says whether hydrogen atoms are missing or whether the coordinates do not match the cell orientation.

#### Preparing a good input

Most problems found with real structures came from the structure file, not from the agent:

- **Use the CIF or the DFT output, not a converted PDB.** A PDB written by Open Babel from a CIF can lose the bonds that cross the cell boundary, label boundary atoms as water (`HOH`), or duplicate atoms there (CC-TAPH-COF). The agent reads CIF directly.
- **Check that every hydrogen is present.** CIFs drawn in Materials Studio often omit the H on N or O. Without them a structure can still be valence-complete in another, wrong form, and then no check fails: ATFG-COF (Tp + hydrazine) without its N–H is a closed-shell C=C–N=N–C=C azo structure. Count the H against the formula of the tautomer you intend (keto-enamine or enol-imine for Tp COFs).
- **Prefer a relaxed geometry.** An idealized CIF (all aromatic C–C 1.40 Å, C–H 1.14 Å) works, but the annealing has to remove its strain; the agent then reports it (§10.8) and a second recharge pass is advisable.
- **Monolayer or stack.** A single layer in c ≈ 30 Å is a non-periodic z axis and a small box; the stacked cell is a 3D-periodic bulk. They are different physical systems (isolated sheet against bulk solid). For CTF-2 they gave the same local geometry and charges within 0.001 e; for imine COFs the stacking may restrain ring rotations that the monolayer leaves free.
- **For DFT, relax the primitive cell**, not the agent's supercell: the supercell only exists because Dynemol needs an orthorhombic box larger than twice the cutoff. Use dispersion (e.g. PBE-D3) for stacks. A stack whose c vector tilts into a slipped arrangement needs an orthorhombic supercell, which exists only when the offset repeats within three layers; relax lengths and positions at fixed angles if only a relaxed AA stack is wanted.

### 10.4 Cell, periodicity and cutoff

- **Orthorhombic cell.** Dynemol takes orthorhombic boxes only. The agent searches integer combinations of a, b and c (each coefficient within ±3) for the smallest cell whose three vectors are orthogonal within 0.1°; among equal volumes it prefers the longest shortest side, then keeping the original vectors. A rectangular cell is kept; a hexagonal layer becomes a × (a + 2b), twice the atoms; a centred-rectangular one a + b, a − b; a stack slipped by a/2 or a/3 becomes a two- or three-layer cell (c′ = 2c − a, 3c − a). An oblique lattice, or a stacking offset that does not fit within three layers, is refused. The cell is rotated onto x, y, z and the small residual skew of a nearly orthogonal choice is removed and reported.
- **Periodicity, from the structure.** An axis is non-periodic only when no bond crosses its boundary and the vacuum gap along it is longer than the cutoff (12 Å, or a longer explicit cutoff), so images could not interact; otherwise it is periodic. A layer in c = 30 Å gets `PBC = [ 1 , 1 , 0 ]`; an AA stack with c = 3.5 Å gets `[ 1 , 1 , 1 ]`. The console and `preparation.json` give the reason for each axis.
- **Cutoff, damping and replication.** Dynemol keeps no neighbour list (pairs are found every step by minimum image), so the only condition is cutoff ≤ L/2 − 0.05 Å on every periodic axis. Without `--cutoff`, the agent tries cutoffs from 12 Å down to a 10 Å floor (0.1 Å steps), takes those needing the fewest atoms, and among them the longest. Without `--damping-wolf`, the damping is 3/cutoff. An explicit `--cutoff` replicates the cell as needed; `--supercell` takes one number per periodic axis and gets the longest cutoff it allows (at most 12 Å, refused below 10 Å).

| Cell (input) | Orthorhombic cell | Supercell | Atoms | Cutoff |
|---|---|---|---|---|
| tb-dd-h monolayer, 22.589 Å hexagonal | 22.589 × 39.084 Å | 1×1 | 144 | 11.2 Å |
| tb-dd-h AA stack, c = 3.5 Å | same | 1×1×6 | 864 | 10.4 Å |
| CTF-2 monolayer, 18.36 Å hexagonal, c = 30 Å | 18.36 × 31.80 Å | 2×1 | 240 | 12.0 Å |
| CTF-2 AA stack, c = 3.36 Å | 18.36 × 31.80 × 3.36 Å | 2×1×6 | 1440 | 10.0 Å |

- **Coordinates.** Dynemol's convention (its barostat folds atoms into [−L/2, L/2)): the centre of a node is at the origin, periodic coordinates lie in [−L/2, L/2), and a non-periodic axis is cut in the middle of its vacuum gap and centred at 0. Forces do not depend on the origin, since every MM term uses the minimum image. If preparation fails, the converted cell is saved as `framework_cell.pdb` in the output directory for inspection.

### 10.5 Fragment

Charges come from a capped gas-phase fragment cut from the periodic framework.

1. **Bonds and classes.** Bonds are found on the periodic graph and atoms are grouped into symmetry classes (Weisfeiler–Lehman refinement).
2. **Units.** The framework is split into units at single bonds between a ring system and atoms outside it (aryl–imine, aryl–aryl …). Atoms joined to a ring system by a double bond in the cell's bond-order structure belong to that system, because an H cap cannot replace half of a double bond: in a β-ketoenamine (Tp-based COFs such as ATFG-COF) the ring's exocyclic C=O and C=CH stay with the ring, and the cut moves out to the C–N bond, with caps on N (–NH–NH₂).
3. **Growth.** From the largest unit, whole units are added shell by shell; pendant groups (–C≡N …) and the chains next to an included ring (–CH=N–) come with it, so caps sit on chain atoms (–N=CH₂) and no ring loses a substituent. Growth stops when every class has an atom more than three bonds from every H cap.
4. **Closed shell.** The fragment must be a neutral closed-shell molecule.

### 10.6 Bond types, atom types and charges

**Bond types.** GAFF2 atom types depend on bond orders, so they must be right. The fragment's bond types are antechamber's own (bondtype, run when it converts the fragment), checked atom by atom: every atom's bond orders must add up to its valence. If any does not, the bond types come from connectivity instead, and a line says so (`bond_types` in the record):

- every atom gets the multiple bonds its valence needs: an atom with one partner left first (nitrile N, carbonyl O), then triple bonds (an alkyne carbon with its alkyne partner: Ph–C≡C–Ph, not Ph=C=C=Ph), then cumulated centres (allene, CO₂), then a Kekulé pairing of the remaining atoms, found by backtracking so that odd rings (the pyrroles of a porphyrin, five-membered heterocycles) are handled, and checked for consistency before use;
- in each cluster of fused six-membered rings, the double bonds are chosen so that as many rings as possible alternate fully, and those rings are marked aromatic (both rings of naphthalene, all four of triphenylene; anthracene's middle ring cannot alternate in any Kekulé structure);
- this covers neutral closed-shell fragments of H, C, N, O, S and halogens; anything else (charged groups, nitro, hypervalent S, P, metals, radicals) stops preparation with an error.

The fallback was needed for 4pe-1p, where antechamber's bondtype made a phenyl ring quinoid with a C=N=C nitrogen typed `n1`, which parmchk2 could not parameterize.

**AM1-BCC charges.** They are built in steps with these bond types, because antechamber's `-c bcc` always re-perceives bond orders: sqm (AM1 Mulliken charges), am1bcc (BCC atom types only), atomtype (GAFF2), and the charges of equivalent atoms averaged, as antechamber does. On n3-cof this reproduces antechamber's `-c bcc` on every atom. parmchk2 then runs on the fragment. AM1 runs as a single point at the given geometry (`maxcyc=0`): a free gas-phase optimization of a capped fragment can leave the conformation that the lattice holds (it twisted the azine of n3-cof by 90° and its triazine–phenyl bonds by 36°, changing the imine carbon charge by 0.06 e), so the geometry is relaxed in the periodic framework instead (§10.8).

**Transfer to the cell.** Charges go to the cell by class: each class gets the mean charge of its fragment atoms more than *s* bonds from every cap. Types go per atom. GAFF2's paired types (ce/cf, cc/cd, ne/nf, nc/nd) encode bond order: a double bond joins an e-like and an f-like atom, a single bond two of the same letter. So one type per class is wrong wherever a double bond joins two equivalent atoms (the six C=C of the 4pe-1p tetraphenylethylene cores would all have become ce-ce, a conjugated single bond). Each atom therefore takes one of the types antechamber gave its class in the fragment interior, chosen so that every bond of the cell, together with the (class, type) of its two atoms' other neighbours, matches a bond of the fragment interior. Every angle, torsion and improper of the cell lies around one of its bonds, so each then has a type combination that occurs in the fragment and has parameters from GAFF2 or the fragment frcmod. Atoms within three bonds of each other share a torsion; each connected group of atoms with a choice is solved by backtracking. The cell then repeats antechamber's own patterns, including where it puts the bond on which the paired types cannot alternate: in a porphyrin macrocycle no alternating cc/cd pattern exists. In DhaTph-COF antechamber splits six porphyrin classes between the two types of a pair (the meso carbons 2 ce + 2 cf); per-class types gave four cd-cd bonds, and matching bond pairs alone typed all eight meso carbons ce, which made angles (nc-cd-ce) and torsions (na-cc-ce-cc) with no parameters in GAFF2. If no per-atom choice exists, the types fall back to one per class with the paired types set from the cell's bond orders, a note says so (also when some bonded terms then lie outside the fragment, which take GAFF2's own parameters), and the checks of §10.7 decide. The cell is neutralized by a uniform shift.

**Charge convergence.** The sum of the class charges over the cell before neutralizing, the *residual*, measures how much the caps still bias the charges. Each fragment is tried at every averaging shell *s* it supports (every class keeps an atom more than *s* bonds from every cap), starting at *s* = 3, with no new AM1-BCC run. While the residual exceeds 0.001 e/atom, a fragment one shell larger is cut and charged. The first level within the limit is used; after four fragments, or when a fragment would exceed 400 atoms, the level with the smallest residual is used and a warning is printed. Each fragment runs in `amber/fragment_NN`, the chosen one is copied to `amber/fragment*.{mol2,json}`, and every level is in `preparation.json` (`charge_convergence`).

| Framework | Residual at *s* = 3 | Converged at |
|---|---|---|
| imine and azine COFs (n3-cof, tapb, tzba, ab-cof) | 0.0001–0.0004 e/atom | *s* = 3 |
| CTF-2, t-cof | 0.0028, 0.0017 e/atom | *s* = 4, same fragment |
| ATFG-COF (β-ketoenamine) | 0.0058 e/atom | second fragment, 246 atoms |

### 10.7 Topology and consistency checks

`amber/periodic.mol2` holds every bond, including those across the boundary; tleap with `set COF box` gives the prmtop (its long-bond warnings for the crossing bonds are expected). `export_dynemol` writes `input.prm` (with `FF-sets 2 2.0 1.2`, the GAFF2 1–4 rules) and `COF.psf`; `input.pdb` uses the GAFF2 types as atom names.

The checks, all in `preparation.json` under `checks`, and the COF parameters (`cof_parameters`):

- **Bond types.** Every bond of the cell must have a (class, type) pair that occurs among the fragment's interior bonds (both atoms beyond the cap shell). Otherwise preparation stops.
- **Parameters.** LEaP stops on any bond, angle or torsion without parameters; the console shows its reasons (`Could not find angle parameter for atom types: …`, `No torsion terms for atom types: …`). With per-atom types copied from the fragment this cannot happen; after the per-class fallback, the message also says how many bonded terms of the cell have type combinations the fragment does not contain.
- **Bond lengths.** GAFF2 equilibrium lengths from the prmtop are compared with the relaxed geometry, per class pair; a difference above 0.03 Å is reported as a warning. A wrong bond-order type typically shows as about 0.1 Å. A smaller excess on many bonds of one kind can mean the cell holds them stretched (ATFG-COF's N–N, 0.035 Å, at the Materials Studio cell).
- **Estimated terms.** Terms that parmchk2 estimated by analogy with a penalty score above 100 and that the cell actually uses are listed, worst first (the console shows six). They are not an error, but they mark the parameters that set ring rotations and are worth checking against DFT scans: terms replaced by a COF parameter set no longer appear here.
- **Paired-type breaks.** GAFF2 marks double bonds in conjugated systems by paired types (an e-like and an f-like atom: ce=cf, cc=cd, ne=nf, nc=nd). Round a porphyrin ring the pattern cannot alternate everywhere, and antechamber breaks it at one meso carbon, which then appears to have two double bonds; torsions about the bonds there may take terms of the wrong bond order. The cell is checked for such atoms (`checks.paired_type_breaks`, with a NOTE); in DhaTph there is one per porphyrin. The porphyrin set gives every torsion about the meso–α bonds one fitted term, so for those torsions it does not matter which side takes the break.
- **COF parameter sets.** Torsions that GAFF2/parmchk2 describe badly at framework linkages are replaced by terms fitted to reference data, kept in `dynemol_agent/data/cof`, one frcmod file per set with a `DIHE` section only; consecutive lines with the same pattern are the Fourier terms of one torsion. Only terms fitted against reference data and checked on a real framework belong there. Entries match by GAFF2 type patterns with `X` wildcards; GAFF2's paired types make them specific (`cf`/`ne`, `ce`/`nf`: a double bond). The matched terms are written into `amber/fragment.frcmod` for the framework's own torsion types; parmchk2's file is kept as `fragment_parmchk2.frcmod`, and `preparation.json` lists the sets read and every torsion replaced (`cof_parameters`). Two entries matching one torsion stop the preparation. The sets shipped now are fitted to PBE0-D3(BJ)/def2-TZVP relaxed scans of model molecules, by rescanning GAFF2 with candidate terms and, where two terms are coupled, fitting them in turn:

  | Set | Bond (patterns) | Term | rms vs PBE0 | Replaces |
  |---|---|---|---|---|
  | `imine_pbe0` | imine C=N of an N-aryl imine (`X-cf-ne-ca`, `X-ce-nf-ca`) | 17 over 2 paths, `X -c2-n2-X` form | 0.28 kcal/mol, 180–135° | a single-bond copy, 1.6 (GAFF2's own C=N: 8.3) |
  | | aryl–N (`X-ca-ne-cf`, `X-ca-nf-ce`) | 0.80 twofold + 0.25 fourfold per path | 0.04, 0–90°; minimum 42° (PBE0 41.6°) | a zero wildcard |
  | | aryl–C of an imine or azine (`X-ca-cf-ne`, `X-ca-cf-h4` and the `ce`/`nf` pair) | 1.0 twofold per path | 0.05 (imine), 0.11 (azine), 0–90° | a three-term estimate, penalty 638–936 |
  | `azine_pbe0` | azine C=N (`X-cf-ne-ne`, `X-ce-nf-nf`) | 22 over 2 paths, `X -c2-n2-X` form | 0.21, 180–135° | a single-bond copy, 1.6 |
  | `porphyrin_pbe0` | porphyrin meso-aryl (`X-ca-ce-cc`, `X-ca-ce-cd`, `X-ca-cf-cc`, `X-ca-cf-cd`) | 1.1 twofold per path | 0.18, 30–90° | 3.77 and 0.585, which put the aryl at 30–45° instead of PBE0's 60–90° |
  | | porphyrin ring, meso–α bonds (`X-cc-ce-X`, `X-cc-cf-X`, `X-cd-ce-X`, `X-cd-cf-X`) | 2.0 twofold per path | ring bending 0.005 Å (out-of-plane rms at each aryl angle, against PBE0) | a patchwork of estimates, 0.12–6.8 (penalties to 541), which let the ring fold |

  Models: N-benzylideneaniline (imine), salicylideneaniline (imine with an ortho-OH, as in DhaTph; used as a check), benzalazine (azine), 5-phenylporphyrin (the ring and meso-aryl terms fitted together: the ring to how much the PBE0 ring bends as the aryl is forced from 90° to 30°, the aryl to the PBE0 energies). The azine N–N keeps GAFF2's `X -ne-ne-X`, which matches PBE0 over the range a framework reaches (180–120°). In TAPB-PDA the imine terms give an N-aryl twist of 43.5° at 0 K (PBE0 44.7°; 88.6° without them) and halve the thermal C=N twist at 300 K. Checks on frameworks with all sets: TAPB-PDA unchanged (N-aryl 43.2°); N3-COF, azine, C=N within 2° of trans (7° without the azine term); DhaTph (idealized CIF, `--recharge 2`), porphyrin out-of-plane rms 0.04 Å (0.36 and 0.59 Å with parmchk2's ring terms; PBE0 model 0.03 Å at the same aryl angle), meso-aryl 65–68° (PBE0 minimum near 60°, flat to 90°), N-aryl 42.3° (PBE0 42°). `--no-cof-parameters` switches the sets off.

### 10.8 Relaxation and recharge (`--recharge N`)

The first charges belong to the input geometry. The framework, with these charges, is relaxed in Dynemol at the fixed cell, and the charges are computed again at the relaxed geometry.

**Annealing.**

| Setting | Value | Why |
|---|---|---|
| Ensemble | NVT, 0 K Berendsen bath, atomic thermostat | velocity scaling by √(1 − dt/τ) each step: a friction 1/(2τ) |
| Time step | 0.5 fs | |
| Chunks | 2 ps | the stopping test runs between chunks |
| τ | 0.1 ps in the first chunk, 0.5 ps afterwards | strong at first to drain the displacement and the stiff modes, then near critical damping for soft collective modes (a rippling sheet), which are overdamped and slow at 0.1 ps |
| Start | at rest, displaced at random (Gaussian, 0.02 Å per component, no net shift, seeded and recorded) | damped dynamics from rest cannot leave a symmetric saddle point, so an exactly planar layer would otherwise stay planar whether or not planar is a minimum |
| Continuation | each chunk continues exactly from the previous one (binary coordinates and velocities) | the cuts add no restart noise |

It stops after at least two chunks, as soon as either the potential energy changes by less than 0.01 meV/atom over a chunk, or the local geometry the charges depend on has settled over a chunk: no bond length changed by 0.002 Å, no bond angle by 0.5°, no heavy-atom torsion by 4° (`stopped_by` records which). Conjugation, and with it the AM1-BCC charges, follows a torsion roughly as sin²θ, so 4° moves charges by about 0.0003 e even for a linkage whose full twist changes them by 0.06 e. The second rule matters for large sheets, which can keep bending slowly for many chunks: a long-wavelength ripple lowers the energy a little and leaves the charges alone, and it is left to thermalization. After ten chunks it stops with a warning; a bond longer than 1.5 × its input length stops preparation.

**Recharge.** The chosen fragment is cut again from the relaxed framework (same atoms, caps placed again) and charged by one AM1-BCC single point, transferred at the same shell. GAFF2 types must not change (otherwise preparation stops); a residual above 0.001 e/atom is reported. The final inputs use the relaxed geometry, the new charges and the same bonded parameters. With N > 1 the pass repeats (relax with the new charges, recharge) until no charge changes by 0.001 e.

**Reports.** Per pass, `preparation.json` (`recharge`) records the residual, the largest and rms charge change, and the largest change from the input of a heavy-atom torsion (dihedrals through a nearly linear group such as a nitrile are skipped, being undefined) and of a ring plane. The ring tilt is the clearer sign of a conformational change: in tb-dd-h (COF-CN), before the COF parameters, one cyano-phenyl ring in three turned by 78° about its N–aryl bond. Two notes follow the passes:

- **Input geometry.** The heavy-atom bond lengths are compared with the input (`geometry_change`, printed as `input geometry: ...`). A DFT-relaxed input changes by about 0.01–0.02 Å rms; above 0.03 Å a NOTE says the input may not be relaxed (tzba, from a CIF, changed by 0.08 Å, its aryl–C(imine) bonds from 1.36 to 1.48 Å).
- **Another pass.** If the last pass changed a charge by more than 0.02 e, a NOTE suggests one more `--recharge` pass, since the last annealing ran with the earlier charges. For tzba the second pass changed no charge by more than 0.001 e.

**Energies across passes.** Each pass starts from a displaced structure, and the displacement alone adds about 10 meV/atom, which the annealing then removes. A second pass that reports about −10 meV/atom with torsions moving by under 1° has therefore not relaxed further. The energy relaxed in pass 1 includes the same contribution.

### 10.9 Card and velocities

The card is NVT (no `pressure_relaxation_time`), Berendsen τ_T 0.1 ps, dt 0.2 fs, 2 ps; one molecule of many atoms, so Dynemol uses the atomic thermostat. `velocity_MM.inpt` holds Maxwell–Boltzmann velocities (m/s) at the target temperature, with no net momentum and scaled to exactly T over 3N − 3 degrees of freedom, and the card sets `read_velocities = true`. Without them Dynemol starts from rest, and the copies of the primitive cell in a supercell then move in lockstep, so the supercell adds no independent atoms. The seed is printed and recorded; `--seed` reproduces a set.

### 10.10 Reading the console and the record

A run with two recharge passes (CTF-2 monolayer):

```
electrostatics   Wolf, cutoff 12 A, damping 0.25 1/A (alpha*Rc 3, erfc 2.2e-05)
fragment 1: 96 atoms (C56 H34 N6), 4 H caps; AM1-BCC ...
charges, shell > 3: residual -0.00285 e/atom
charges, shell > 4: residual -0.00070 e/atom  (within the limit)
anneal 1: ... 5 chunk(s), E pot -23.873 meV/atom, last chunk -0.0117 meV/atom;
    local geometry over the last chunk: bonds 0.0010 A, angles 0.11 deg,
    torsions 1.11 deg; settled (local geometry)
recharge 1: residual -0.00073 e/atom; charge change max 0.0090 e, rms 0.0050 e;
    largest change from the input: torsion 9.3 deg, ring tilt 12.7 deg
anneal 2: ... 2 chunk(s), E pot -9.709 meV/atom ...; settled (energy)
recharge 2: ... charge change max 0.0005 e, rms 0.0003 e ...
input geometry: heavy-atom bonds changed by rms 0.017 A (largest 0.024 A)
cell             60 atoms, a 18.360 b 18.360 c 30.000 A, gamma 120.00
box              36.720 x 31.800 x 30.000 A, supercell 2x1x1, 240 atoms,
                 PBC [1, 1, 0]
bond types       every cell bond type pair occurs in the fragment interior
bond lengths     GAFF2 r0 vs relaxed: largest |r0 - r| 0.020 A (0 above 0.03 A)
layer wave       amplitude 0.79 A, wavelength 24.0 A (77% of the heights; heights rms 0.64 A)
estimated terms  3 parmchk2 term(s) with penalty > 100 (worst first) ...
COF parameters   5 torsion type(s) from imine_pbe0 (dynemol_agent/data/cof)
```

What to look at, in order:

| Line | Healthy | Look closer when |
|---|---|---|
| `charges, shell` | within the limit | the limit is not reached (warning); see the residuals per level |
| `bond types` (record) | `antechamber` | `connectivity`: check the fragment's bond orders in `fragment_bcc.mol2` |
| `anneal` | settled in 2–9 chunks | ten chunks; a bond stretch stop |
| `recharge`, charge change | below 0.02 e, and 0.001 e in the last pass | above 0.02 e: run another pass |
| `recharge`, torsion / ring tilt | a few degrees to ~20° | tens of degrees: a ring rotated or flipped; compare with DFT (§10.14) |
| `input geometry` | 0.01–0.02 Å rms | above 0.03 Å: an unrelaxed input |
| `bond lengths` | no line above 0.03 Å | a warning: a wrong bond type (~0.1 Å) or a strained cell |
| `layer wave` (layers only) | amplitude below 0.5 Å | above 0.5 Å (NOTE): the layer buckles; check with `--expand-cell 1` (§10.14) |
| `estimated terms` | listed for review | ring–ring torsions with high penalties |
| `COF parameters` | the expected linkages replaced (TAPB-PDA: 5 torsion types: 2 C=N, 1 N-aryl, 2 C-aryl) | `no set (none matches)` for a framework whose linkage a set covers: check its GAFF2 types |

### 10.11 Relaxation and thermalization of frameworks

`run-all --output RUN` on a directory prepared by `prepare-framework` (`kind: framework` in `preparation.json`) follows the NVT route; `relax` and `thermalize` with that `--output` do the same phases one at a time. `relax-internal-T` and `production-check` do not apply. All segments use the atomic Berendsen thermostat, dt 0.2 fs and τ_T 0.1 ps, which are also the production settings.

| Phase | What runs |
|---|---|
| relax | 2 ps NVT from `input.pdb` and the Maxwell–Boltzmann velocities (`relaxation/stage_01_relax`); absorbs the first relaxation from the reference geometry, not screened |
| pilot | 20 ps (`thermalization/stage_00_pilot`) |
| extensions | 10 ps each, until the trailing 20 ps window passes; budget 120 ps including the pilot |
| production check | 10 ps, screened on its own 10 ps window; if it fails, one more 10 ps check continues from it (`production_check_02`) |
| production input | written from the passed check: NVT card, final coordinates, `velocity_MM.inpt`, force field |

Screening reads `ancillary.trunk/nuclear_dyn.dat` (Dynemol writes `thermodynamics.dat` only with a barostat), in five equal blocks over the window:

| Quantity | Requirement |
|---|---|
| Temperature | \|mean − T\| ≤ 5 K, 2 SE ≤ 5 K, drift ≤ 5 K |
| Potential energy | 2 SE ≤ 1 meV/atom, drift ≤ 1 meV/atom |

A drift over its limit passes if it lies within 2σ of its noise and below 3 × the limit, as for liquids. Pressure, density and internal temperature are not screened: the cell is fixed and the thermostat is atomic.

Every segment is validated before it is screened:

- Dynemol's run checks (as for liquids);
- total energy equal to kinetic + potential in `nuclear_dyn.dat`;
- the reported temperature equal to the one reconstructed from the kinetic energy with `atomic_dof − conserved_dof` (within 0.1 K), which also catches a Dynemol build and an agent that count degrees of freedom differently;
- bond integrity: every bond of the prepared structure shorter than 1.5 × its prepared length in the final frame. A broken bond stops the run with an error, since continuing would thermalize a different molecule.

**Comparing potential energies between runs.** The absolute potential energy depends on the cutoff and the Wolf damping, through the Wolf self-energy term −(erfc(αR_c)/2R_c + α/√π)·Σq², a constant for given settings. Compare potential energies only between runs with the same cutoff and damping. For tb-dd-h (mean q² = 0.076 e²) the term is −164.7 meV/atom at 11.2 Å and α = 0.268 Å⁻¹, and −153.6 meV/atom at 12 Å and α = 0.25 Å⁻¹; the 144- and 288-atom monolayers differ by +10.5 meV/atom in E pot for this reason alone. The screening is not affected, since it only compares segments of one run.

### 10.12 Output directory

```text
RUN/
  input.pdb             relaxed framework, GAFF2 types as atom names
  card.inpt             NVT card (§10.9)
  velocity_MM.inpt      Maxwell-Boltzmann velocities
  preparation.json      the record: conversion, fragment, charge_convergence,
                        annealing, recharge, geometry_change, layer_wave, checks, cof_parameters, file hashes
  forcefield/           input.prm, COF.psf
  framework_cell.pdb    only after a failure: the converted cell
  amber/
    fragment_01/ ...    one directory per fragment tried
    fragment.mol2, fragment.json, fragment_bcc.mol2, fragment.frcmod
                        the chosen fragment: classes and caps, charges, terms
    fragment_parmchk2.frcmod   parmchk2's terms, when a COF parameter set replaced some
    periodic.mol2, tleap.in, tleap.log, COF.prmtop, COF.inpcrd
                        topology at the input geometry
    recharge_01/ ...    per pass: recut fragment, charges, new topology
  anneal_01/ ...        per pass: start.pdb (displaced), chunk_01/, chunk_02/ ...
  relaxation/stage_01_relax/    after run-all (§10.11)
  thermalization/       pilot, extensions, production_check/, final_decision.json
  production_input/     only if the production check passed
```

The final force field comes from the last `recharge_NN` (or from `amber/` with `--recharge 0`); `preparation.json` lists the files used and their hashes.

### 10.13 Frameworks tested

| Framework | Linkage / feature | Cell | Notes |
|---|---|---|---|
| n3-cof | azine, triazine node | PBE0 monolayer | reproduces antechamber's `-c bcc` exactly |
| CTF-1, CTF-2 | triazine, biphenyl / naphthalene (fused rings) | PBE0 monolayer; CIF monolayer and AA stack | CTF-2 monolayer and stack agree within 0.001 e |
| ab-cof | azine | PBE0 monolayer | long-wavelength ripple, 1.4 Å rms |
| tb-dd-h (COF-CN) | imine, nitrile pendant | PBE0 monolayer | used for the cutoff and replication rules; N-aryl twists 38–57° with COF parameters, around a 1.2 Å layer wave |
| 4pe-1p | imine, tetraphenylethylene | PBE0 monolayer | needed the connectivity bond types and per-atom paired types |
| tapb, tti, t-cof, tzba | imine | PBE0 and CIF monolayers; t-cof 2×1 supercell | N-aryl twists 45–90° without COF parameters (TAPB-PDA 43.5° with them, PBE0 44.7°); tzba from an idealized CIF (input-geometry NOTE) |
| ATFG-COF | β-ketoenamine (Tp + hydrazine), N–H added | CIF AA stack, 1008 atoms | cut at C–N; slow charge convergence; strained N–N |
| AEM-COF-1 | boronate ester, alkyne | CIF | stopped at the input (boron) |
| CC-TAPH-COF | | oblique CIF | refused: oblique cell, and a damaged CIF |

### 10.14 Limitations

- **Fixed cell, NVT only.** No barostat and no cell relaxation; the cell must come from experiment or DFT.
- **Elements and chemistry.** H, C, N, O, F, P, S, Cl, Br and I in neutral closed-shell frameworks. Boron (boronate esters, boroxines) needs parameters outside GAFF2 and is refused; so are metals, charged groups and radicals.
- **Cells.** Oblique lattices and stacking offsets that do not repeat within three layers have no orthorhombic supercell within 0.1° and are refused; straining the cell is not offered.
- **Missing hydrogens are not detected** when the structure without them is still valence-complete (§10.3).
- **Charges** come from a capped gas-phase fragment of one layer: interlayer polarization in stacks is not included.
- **Imine torsions.** With GAFF2 as parmchk2 completes it, the C=N double bond of an imine (`ce=nf`, `cf=ne`) takes a single-bond term (`ca-cf-ne-ca` / `ca-ce-nf-ca`, penalties 312–492) and is about ten times softer than in a PBE0 scan of PhCH=NPh, and the aryl–N bond has no torsion at all (zero wildcard `X -ca-ne-X`), so its ring turns perpendicular: 45–90° in every imine framework tested, against 42° in the PBE0 scan, 45° in the converged PBE0 TAPB-PDA monolayer and 40–55° in crystals of N-benzylideneanilines. The COF parameter set `imine_pbe0`, applied by default, replaces both with terms fitted to PBE0 (§10.7); frameworks prepared before it, or with `--no-cof-parameters`, carry these errors. What the sets cannot fix: in an imine with an ortho-OH (DhaTph) GAFF2 makes the O–H···N hydrogen bond too weak (H···N 1.78 against 1.69 Å; breaking it by turning the ring costs 12.7 against 16.9 kcal/mol), and the OH-bearing ring carbon has the same type as any other, so no torsion entry can single it out: that ring stays planar but twists more at room temperature than it should. The azine N–N is right over 180–120° but too soft towards s-cis (8.8 against 14.7 kcal/mol at 0°), which a framework does not reach. With parmchk2's ring terms the GAFF2 porphyrin core is not flat even with the meso-aryl at 90° (out-of-plane rms 0.09 Å, PBE0 0.001 Å) and bends twice as easily as in PBE0; in DhaTph the porphyrins saddled by 0.3–0.6 Å. The porphyrin set's ring term makes the isolated ring flat and as stiff as in PBE0, and the DhaTph porphyrins flat (0.04 Å). Monolayers optimized from a perfectly flat start can be PBE0 saddle points (TAPB-PDA is 0.92 eV per cell lower with twisted rings), so a flat DFT reference is not proof that the rings are coplanar.
- **Layer waves.** A free-standing layer relaxed at the reference cell can bend at the longest wavelength the box allows. GAFF2 bonds are about 0.5% longer than PBE0 bonds, so the layer is compressed at the PBE0 cell and buckles: N3-COF bends with a 2.4 Å amplitude at the PBE0 cell, 1.9 Å with a and b 0.5% longer, and is flat at 1% longer; CTF-1, which has no imines, goes from 2.05 Å to 0.03 Å with `--expand-cell 1`, its ring tilts from 17° to under 1°. In PBE0 itself the flat N3-COF layer is a minimum and the GAFF2 wave relaxes away. The wave is measured after the last annealing (`layer_wave`: the single plane wave that fits the heavy-atom heights best); above 0.5 Å a NOTE suggests preparing again with `--expand-cell 1`. If the wave goes, it comes from the cell. Measured with COF parameters (amplitude): TAPB-PDA 0.20 Å, 4pe-1p 0.13 Å; tti 0.88, t-cof 1.12, tb-dd-h 1.21, CTF-2 0.79, CTF-1 2.05, ab-cof 2.10 Å; tzba 3.35 Å (idealized CIF). Twists vary more in a rippled layer, because each ring sits on a differently bent part of it. In an AA stack all layers bend together. Which cell to simulate (the DFT one, or one expanded to the GAFF2 lattice) is the user's choice; the agent reports the wave and does not change the cell by itself.
- **Seed dependence.** Where a torsion is soft, different seeds can relax to slightly different twisted minima (tzba: largest ring tilt 77° or 88°) with nearly the same charges; pass `--seed` for reproducible preparations.

## 11. Inputs, outputs and restart semantics

The standard liquid directory is organized as follows (selected files, not exhaustive); the framework directory is in §10.12:

```text
RUN/
  input.pdb
  card.inpt
  preparation.json
  amber/                         Amber input/output and parameter provenance
  forcefield/                    typed PDB, residue PSF and input.prm
  packing/                       Packmol input/output
  relaxation/
    workflow_history.json
    stage_01_quench/
    stage_02_relaxation/
    stage_03_density/
    stage_04_stabilize/
  warm_start/                    velocity_MM.inpt and warm_start.json for stage_01 (§6)
  relax_internal_T/              optional internal-temperature reset (§6.1)
    workflow_history.json
    final.json
    cycle_01/ ... cycle_NN/      sandbox.trunk/relax_internal_T.json, velocity_MM.source
  thermalization/
    config.json                  settings, targets and source
    workflow_history.json        one record per segment, with its screening result
    final_decision.json          decision, production check, last_directory
    stage_00_pilot/
    stage_01_extension/ ...      only if the pilot did not pass
    production_check/
  production_input/              production run input (§7.4): card.inpt, input.pdb,
                                 velocity_MM.inpt, input.prm, RES.psf, production.json
```

Each managed MD stage has its own input and output files. Important files include:

| File | Role |
|---|---|
| `card.inpt` | Effective native MD settings |
| `input.pdb` | Typed structure, atom ordering and periodic cell |
| `input.prm`, `RES.psf` | Dynemol force-field parameters and connectivity |
| `velocity_MM.inpt` / `velocity_MM.out` | Velocity input / endpoint output |
| `sandbox.trunk/coords.inpt` / `coords.out` | Full-precision coordinate restart input / output |
| `agent_restart.json` | Input mode, version and input checkpoint hash when binary |
| `sandbox.trunk/relax_internal_T.json`, `sandbox.trunk/velocity_MM.source` | relax-internal-T cycle provenance and the velocities before the reset |
| `launcher_run.log` / `launcher_preview.log` | Captured launcher console output |
| `log.trunk/MM_log.out` | Native MM execution log |
| `log.trunk/thermal_metadata.dat` | Effective thermal degrees of freedom and thermostat type |
| `ancillary.trunk/nuclear_dyn.dat` | Nuclear temperature and energies |
| `ancillary.trunk/thermodynamics.dat` | Thermodynamic series including density and pressure |
| `frames.pdb` | Saved molecular configurations |

The launcher uses `AGENT=ON` and sets `AGENT_RESUME=ON` for binary input, `OFF` otherwise. The coordinate checkpoint is validated for its format, expected atom count and applicable step/checksum. Binary continuation requires matching velocities and `read_velocities=true`. The formatted PDB remains necessary for topology and atom identity. Do not substitute a rounded PDB endpoint for a missing managed binary checkpoint. Legacy PDB initialization is explicitly distinguished and may be permitted for a compatible legacy source; it is not a silent fallback for broken managed runs.

Execution validation checks logs, numerical values, step grids, final frame, velocity and restart artifacts. It is not a guarantee of bitwise continuous trajectories or equilibrium. The Test 34 controlled restart experiment established binary transfer and matching initial potential at the tested boundary, not identical long-time trajectories; chaotic divergence and thermostat/barostat state require care.

Workflow histories contain effective cards, statuses, timing, warnings/errors, validation flags, analysis, decisions and elapsed physical time. Read the last completed record and the final decision together. Do not edit saved histories to force a pass. Absolute source paths are present in some configuration/history files; keep runs in place or account for this when moving them.

## 12. Python interfaces and module map

### 12.1 Low-level execution

For custom workflows, use the Python interfaces rather than constructing a stage by hand. This example assumes that `RUN` is already prepared and contains the named inputs. It launches a new calculation only if you explicitly call `run`.

```python
from pathlib import Path
from dynemol_agent.dynemol import prepare_run, run
from dynemol_agent.run_validation import check_run

source = Path('simulations/clb_tutorial')
workdir = Path('simulations/clb_manual_quench')
result = prepare_run(
    workdir, source / 'input.pdb',
    [source / 'forcefield/input.prm', source / 'forcefield/CLB.psf'],
    source / 'card.inpt', system_kind='periodic',
)
if not result.ok:
    raise RuntimeError('; '.join(result.errors))
for warning in result.warnings:
    print('Warning:', warning)
# Explicitly launch only after reviewing inputs:
# run(workdir)        # launcher: $DYNEMOL_AGENT_LAUNCHER, or launcher=PATH
# checked = check_run(workdir)
# if not checked.ok:
#     raise RuntimeError('; '.join(checked.errors))
```

`prepare_run` assembles and validates inputs without executing MD; it requires a new directory. `write_card(template, output, updates)` changes only existing active assignments, preserves original spelling/comments and refuses overwrite. `preview(workdir, launcher=...)` invokes the actual engine in preview mode; it is not a pure dry run and must use a disposable directory separate from the real run. `run` executes synchronously and refuses to overwrite existing output artifacts. `check_run` returns validation status, warnings and errors.

For a custom continuation from a validated source, `dynemol_agent.continuation.prepare_continuation(previous, workdir, forcefield_files, duration_ps=..., steps=..., system_kind='periodic')` (`system_kind='framework'` for a framework) assembles a new directory from the endpoint. Then inspect and run separately. `dynemol_agent.workflow.Stage` and `run_workflow` support a prescribed multi-stage protocol. Review the source signatures and tests for advanced use; these research interfaces are not a stable public API contract.

### 12.2 Module inventory (28 modules)

| Subsystem | Modules (under `dynemol_agent/`, suffix `.py` omitted) |
|---|---|
| Structure and parameterization | `smiles_to_pdb`, `psf_geometry`, `pdb_utils`, `packmol`, `ambertools`, `dynemol_ff`, `prepare_dynemol`, `framework`, `framework_prepare` |
| Engine integration | `dynemol`, `card_validation`, `continuation`, `run_validation` |
| Workflow orchestration | `liquid_workflow`, `workflow`, `relax_internal_T`, `thermalization`, `framework_thermalize`, `production_input`, `workflow_history` |
| Physical analysis and screening | `analysis`, `thermal`, `equilibration` |
| Diagnostics and reporting | `report`, `check_plot`, `visualization`, `errors`, `check_env` |

The command-line drivers are invoked with `python3 -m dynemol_agent.MODULE` from the repository root. Many modules are libraries, not CLI applications; use the source and unit tests for their functions. The legacy experiment scripts should not be mistaken for the recommended workflow entry points.

## 13. Validation and troubleshooting

### 13.1 Regression and scientific tests

```bash
OPENBLAS_NUM_THREADS=1 python3 -m pytest tests -v
OPENBLAS_NUM_THREADS=1 python3 -m pytest tests/test_improper_export.py -v
OPENBLAS_NUM_THREADS=1 python3 -m pytest -v \
    tests/test_framework.py tests/test_framework_prepare.py
```

The framework tests run the whole preparation with model AmberTools and a model Dynemol (no external programs), and check the bond-type rules on small molecules and on a real cell (ATFG-COF).

The CLB improper fixture exercises actual Amber topology conversion when ParmEd is installed. The optional independent force test compiles the engine's dihedral routine with a test harness (requires gfortran):

```bash
python3 tests/validate_improper_forces.py /path/to/Dynemol/f_dihed.f
```

Locate the actual routine in your engine checkout. This does not imply the full Intel-dependent engine can be built with gfortran. Explicit runtime validation scripts, such as `validate_agent_restart_runtime.py` and `validate_restart_continuity.py`, run scientific calculations and are not interchangeable with inexpensive unit tests. Inspect their source/options and use independent directories.

### 13.2 Error messages

Expected failures (input checks, external programs, files) end the command with exit code 2 and one block, without a Python traceback:

```
PREPARE FAILED [input_structure]
3 of 3 atom records have no chemical symbol (PDB columns 77-78).
  line 4: HETATM    1 HW   WAT     1       9.626   6.787  12.673
  ...
Where: inpts/WAT.pdb
Fix:   give a PDB with atom types in columns 13-16 and chemical symbols in 77-78, or let the agent build the molecule: --component RES COUNT (from its PSF)
```

The bracket names the stage: `input`, `input_structure`, `parameterization`, `topology`, `composition`, `box`, `forcefield_export`, `prepare_dynemol` for liquids; `input` (also unsupported elements), `launcher`, `framework` (cell, bonds, types), `fragment`, `parameterization`, `topology`, `box`, `card`, `anneal` and `recharge` for frameworks (`PREPARE-FRAMEWORK FAILED [stage]`). Add `--debug` after the subcommand to see the traceback. Unexpected errors (program defects) always show their traceback. A failed preparation also writes `preparation_failure.json` when it reaches the force-field export.

When the export finds conflicting parameters and the repository holds a validated override for that residue name (`overrides/RES.frcmod`, e.g. `DMS.frcmod` for DMSO), the message names it. The override is never applied automatically: pass it with `--frcmod` in a fresh `--output`.

### 13.3 Troubleshooting table

| Symptom | Diagnosis / action |
|---|---|
| `ModuleNotFoundError` or ParmEd test skipped | Activate correct environment; verify `which python3`, `python3 -m pip show ParmEd`; check AmberTools `PYTHONPATH` |
| Packmol rejects PBC syntax | Check actual executable on PATH; use periodic-capable Packmol, not an older AmberTools copy |
| Antechamber typing fails | Check input element symbols, atom naming, hydrogens and connectivity; do not pass Dynemol uppercase force-field labels as GAFF element information |
| `ATTN` or LEaP failure | Inspect generated frcmod and `amber/tleap.log`; resolve parameters scientifically |
| Conflicting bonded parameters / unsupported interaction | Inspect `preparation_failure.json`, topology and provenance; use validated explicit overrides only, prepare in a new directory |
| Cell or packing check fails | Verify density, molecule count, cutoff/cell limits, molecular size and Packmol tolerance; do not suppress distance checks |
| `Prepared input changed` | Manifest hash mismatch; restore exact original inputs or prepare a new run |
| Output directory already exists | A run/output already exists; retain it and choose a fresh directory, or remove it if it is a failed attempt |
| Launcher failure or nonfinite MD values | Inspect launcher/native logs and effective card, geometry, forces, timestep and thermostat/barostat settings |
| Final frame atom identity/order mismatch | Check actual atom identity fields, residue numbering and ordering; Dynemol PDB element field may not be reliable in output; do not bypass genuine ordering errors |
| Missing binary checkpoint or velocities | Incomplete or incompatible engine output; inspect agent support, preserve evidence, do not downgrade silently to PDB |
| Missing thermal metadata | Verify engine build and thermal mode; archived analysis does not authorize a live screening pass |
| COM temperature near 300 K, internal temperature far from it (hot or cold) | Not yet equipartition; run `relax-internal-T` before thermalization (§6.1); confirm the engine uses the rigid-molecule barostat (§6.2) |
| `barostat.f: volume scaling factor <= 0` | Pressure far from target with a very short pressure coupling time; increase `pressure_relaxation_time` for that stage or inspect the starting geometry for overlaps |
| `stop_budget` with unused time | Next full segment exceeds budget; check remaining time and authorize an explicit extension if appropriate |
| Production check fails | Compare the shifts with the thermalization window; a shift larger than its 2 SE points to coupling sensitivity; review before production. No `production_input/` is written |
| `PREPARE-FRAMEWORK FAILED [input]`: boron or another element | GAFF2/AM1-BCC cannot parameterize it (§10.3); boron COFs are not supported yet |
| `[framework]`: no orthorhombic cell | An oblique lattice or a stacking offset beyond three layers (§10.4); check the cell, or relax it at fixed angles |
| `[framework]`: unusual coordination | Missing hydrogens, or coordinates that do not match the cell; open `framework_cell.pdb` |
| `[fragment]`: no valid bond-order structure | A charged or radical fragment, or missing H; check the structure against its formula (§10.3) |
| Charge residual above the limit (warning) | Ring–ring or cross-conjugated linkers; the record lists every level; accept or supply a better cell |
| `NOTE: ... the input may not be relaxed` | An idealized (CIF) geometry; use `--recharge 2` or a DFT-relaxed cell |
| Large torsion or ring-tilt change after recharge | Soft, estimated torsions (N-aryl imines); compare with DFT (§10.14) |

## 14. Production, reproducibility and limitations

### 14.1 Before production

After `passes_screening`, review raw time series, internal and atomic temperatures, density, pressure, potential energy, molecular geometry and relevant structural observables (e.g. RDFs, orientational or conformational distributions). Compare independent replicas and assess autocorrelation and effective sample sizes for the actual scientific quantity. Select an ensemble, time step, coupling, duration and output stride appropriate for production. When the production check passes, `RUN/production_input/` holds the inputs of a production run (§7.4); adjust its length and outputs, or prepare another continuation with an explicitly chosen card. The agent does not launch production runs. Keep the equilibration endpoint and its parameters unchanged as provenance.

### 14.2 Record and preserve

For each significant simulation, record both software commits, the engine build and launcher, external tool versions, Python environment, input checksums, parameter sources, molecular composition, seeds, ensemble, physical settings, all stage cards and outputs, budget changes and final decisions. Suggested commands (replace the engine path):

```bash
git rev-parse HEAD
git -C /path/to/Dynemol rev-parse HEAD
python3 --version
python3 -m pip freeze
command -v packmol antechamber am1bcc atomtype parmchk2 tleap
```

Keep the agent repository and the Fortran repository under separate version control. Back up generated simulations, particularly binary coordinates, velocities, raw observations, stage histories and final decisions, outside Git. A Git clone recovers tracked code and fixtures, not ignored simulation trajectories or locally installed executables. Verify restoration from backups and retain original paths. Never commit access tokens, private keys or secrets in run configurations.

### 14.3 Scientific limitations

- Validation covers the tested systems: neutral molecular liquids (Mode 1), water–acetonitrile mixtures, a solute in water, dissociative water pure and mixed, and a charged host–guest complex with counter-ions (Mode 2; see `docs/development_history.md`), and the frameworks of §10.13. The framework limitations are in §10.14. Constrained systems, other temperatures and pressures, and QM/MM automation are not established.
- Targets are read from the card; preparation accepts other temperatures and pressures, but only 300 K and 1 atm have been tested.
- GAFF2 conversion rejects interactions that cannot be represented by the engine. DYN-001 explicit 1–4 LJ handling remains open; DYN-002 optimization robustness and DYN-003 PDB format are documented limitations.
- Block uncertainties and the time-to-target estimate are approximate.
- A successful launcher exit, numerical validation, screening pass and scientific production readiness are distinct milestones. A fixed-duration run is not necessarily equilibrated.
- `relax-internal-T` applies to molecular-thermostat, fully flexible liquids; it resets internal velocities and does not modify coordinates, force field or thermostat. Its convergence rule uses tail means of 0.5 ps cycles.
- Thermalization extends in fixed 10 ps segments; it does not change force-field parameters, thermostat, time step or budget autonomously, and the production check reports without acting.
- Python regression tests (283) do not validate all combinations of external tools and engine branches.

## 15. Further documentation

- [Dynemol engine user guide](Dynemol_user_guide.pdf): native engine installation, card keywords, input/output formats and background.
- [Known issues](known_issues.md) and [simulation protocol](simulation_protocol.md): engine limitations and isolated force-field numerical validation settings (not condensed-phase production settings).
- [Improper export](improper_export.md): torsion mapping, constraints and numerical validation.
- [Test inventory](test_inventory.md): development and regression-test organization.
- [Development history](development_history.md): the tests behind the defaults.
- [Examples](../examples/README.md): inputs and commands of tested systems.

For questions or bug reports, include the agent and engine commit hashes, exact command, effective card, relevant validation errors and a minimal reproducible example. Do not publish confidential structures or credentials. Keep this guide updated when changing supported regimes, command-line options, file schemas, defaults or validation policy.
