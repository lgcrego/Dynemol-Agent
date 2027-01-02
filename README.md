# Dynemol-Agent

Dynemol-Agent prepares, relaxes and thermalizes liquids, solutions and periodic covalent
frameworks (COFs) for the [Dynemol](https://github.com/lgcrego/dynemol) molecular dynamics
engine, without manual steps.
It builds the system, runs Dynemol stage by stage, judges each stage with statistical tests
(temperature, pressure, density, potential energy, internal temperature), extends the run
when needed, and finally checks the thermalized state at production settings. When that
check passes it writes a complete production input set; when anything fails it stops with a
short message that says what went wrong and how to fix it.

## Two ways to describe a system

**Mode 1 — a pure liquid from SMILES.** RDKit builds the molecule, AmberTools gives it GAFF2
parameters and AM1-BCC charges, the force field is converted to Dynemol's format and Packmol
fills the box.

```bash
dynemol-agent run-all --smiles 'Clc1ccccc1' --residue CLB --formula C6H5Cl \
    --count 100 --density 1.098 --output runs/clb
```

**Mode 2 — your own force field** (mixtures, solutions, ions, published models, Dynemol's
dissociative water). Give a directory with `input.prm` and one `RES.psf` per species. Each
species may come with a single-molecule PDB, be built from its PSF, or the whole system may
be given as one PDB:

```bash
dynemol-agent run-all --dynemol-ff examples/water_acetonitrile \
    --component WAT 200 --component ACN 200 --density 0.845 --output runs/water_acn

dynemol-agent run-all --dynemol-ff my_ff --structure my_ff/system.pdb --output runs/mine
```

**Periodic frameworks.** Give one unit cell (PDB with `CRYST1`, CIF, or XYZ with lattice
vectors). The agent builds an orthorhombic supercell, gives the framework GAFF2 parameters
and AM1-BCC charges from a capped fragment, relaxes it in Dynemol at the fixed cell and
recharges it at the relaxed geometry; `run-all` then relaxes and thermalizes it in NVT:

```bash
dynemol-agent prepare-framework CTF-2.cif --recharge 2 --output runs/ctf2
dynemol-agent run-all --output runs/ctf2
```

## What a run does

| phase | what happens |
|---|---|
| `prepare` | build and check the system; write `card.inpt`, `input.pdb` and the force field |
| `relax` | four short stages from a 300 K warm start (quench, relaxation, density, stabilization) |
| `relax-internal-T` | bring the intramolecular temperature to the bath temperature (molecular thermostat) |
| `thermalize` | 20 ps pilot, 10 ps extensions as needed (120 ps budget), screened on a 20 ps window |
| production check | 10 ps at production coupling; on success, `RUN/production_input/` holds the production inputs |

Rerunning the same command resumes after the last finished phase. `--stop-after prepare`
checks the inputs in seconds.

## Installation

Python 3.11 or newer, in a virtual environment:

```bash
git clone https://github.com/lgcrego/Dynemol-Agent && cd Dynemol-Agent
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt      # versions verified in development
python -m pip install -e .                     # the dynemol-agent command
```

External programs, not bundled:

- **Dynemol**, `SingleNode` branch, built with the agent interface (December 2026 or later), and
  a launcher script that runs it in the current directory: copy
  [`examples/launcher/run-dynemol.sh`](examples/launcher/run-dynemol.sh) and
  `export DYNEMOL_AGENT_LAUNCHER=/path/to/run-dynemol.sh` (or pass `--launcher`);
- **Packmol** (packing);
- **AmberTools** (`antechamber`, `parmchk2`, `tleap`) for Mode 1, plus `am1bcc` and `atomtype` for frameworks.

Then check what was found:

```bash
dynemol-agent check-env
OPENBLAS_NUM_THREADS=1 python -m pytest -q tests        # 282 tests
```

## Documentation

- [User guide](docs/Dynemol-Agent-user-guide.md): installation, liquids (both modes) and
  frameworks (chapter 10), all options, the screening criteria, outputs, restart and
  troubleshooting.
- [Examples](examples/README.md): inputs and commands of tested systems.
- [Known issues](docs/known_issues.md) of the Dynemol engine relevant to the agent.
- [Development history](docs/development_history.md): the tests behind the defaults.
- [`utils/`](utils/): analysis helpers (e.g. proton transfer in dissociative water).

## Scope and limits

Passing the agent's screening means the monitored averages are stable and on target within
their statistical uncertainty; it is not a proof of equilibrium for every property. Densities
depend on the force field and on the electrostatics settings (`--cutoff`, `--damping-wolf`),
which are not chosen automatically. Mode 1 covers one neutral closed-shell molecule per run;
everything else goes through Mode 2. Periodic covalent frameworks (layers, stacks, 3D nets, as defined by the cell) run in NVT
at the given cell; boron, metals, charged frameworks and oblique cells are not supported
(guide, §10.14).

## Licence

MIT; see [LICENSE](LICENSE).
