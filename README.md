# Dynemol-Agent

Python framework for preparing, executing, validating and controlling classical molecular dynamics simulations with the Dynemol Fortran engine. Development snapshot: Test 41 (chlorobenzene), December 2026.

## User guide

See the [comprehensive Dynemol-Agent User Guide](docs/Dynemol-Agent-user-guide.md) for installation, tutorials, command-line reference, physical assessment, thermalization, restart procedures and troubleshooting.

## Architecture

- `tools/`: molecular packing and GAFF parameterization, force-field export, simulation preparation and execution, binary continuation, workflow history, physical and statistical analysis, and thermalization with fixed extensions and a production-coupling check.
- `tests/`: offline unit and regression tests, dataset-dependent diagnostics and scientific runtime validation scripts. `tests/fixtures/clb_impropers/` contains the AMBER reference topology and coordinates.
- `molecules/`: molecular templates and supplementary parameters, including the DMS override.
- `docs/`: engine guide, protocol, known issues and force-field notes.

Experimental tools, replay data, development notes and the former Kalman/adaptive thermalization controllers removed in the December 2026 cleanup remain available at the git tag `pre-cleanup`.

Historical development scripts that depend on old simulation directories are archived locally in `legacy_tests/` and excluded from Git. Generated `simulations/` and `downloads/` also require a separate backup.

## Installation

Use Python 3.11 and a virtual environment. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt   # exact versions verified in development
python -m pip install -e .                  # adds the dynemol-agent command (pyproject.toml)
```

`dynemol-agent ARGS` is equivalent to `python -m tools.liquid_workflow ARGS`, and
`dynemol-agent-plot` to `python -m tools.visualization`. The editable install (`-e`) keeps the
command pointing at this checkout, so `git pull` or copied files take effect without reinstalling.

NumPy and ParmEd versions reflect the known Test 41 environment; other dependency versions should be recorded from the working installation. Do not replace a functioning environment merely to create the repository. RDKit (required) generates molecular structures from SMILES, Matplotlib provides visualization, and SciPy statistical analysis.

External dependencies (not bundled): Packmol 21.2.3, AmberTools 24 (`antechamber`, `parmchk2`, `tleap`), a compatible Dynemol SingleNode executable and launcher (default `~/bin/run-SN.sh`), and a Fortran compiler for force validation. Ensure these executables are available and that AmberTools does not override the active Python environment or select an older Packmol. Record the engine source revision and launcher configuration separately; binary restart compatibility depends on the engine. See `docs/known_issues.md` for deferred engine limitations.

## Example: liquid chlorobenzene

Run from the repository root, using a new simulation directory:

```bash
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow prepare \
  --molecule molecules/CLB.pdb --residue CLB --formula C6H5Cl \
  --count 100 --density 1.098 --temperature 300 --pressure 1 \
  --output simulations/example_clb
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow relax \
  --output simulations/example_clb
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow relax-internal-T \
  --output simulations/example_clb --dry-run
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow relax-internal-T \
  --output simulations/example_clb
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow thermalize \
  --output simulations/example_clb --dry-run
```

To run the whole preparation and thermalization with one command (prepare, relax,
relax-internal-T, thermalize; finished phases are skipped when the same command is
rerun, progress is recorded in `RUN/pipeline.json`):

```bash
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow run-all \
  --molecule molecules/CLB.pdb --residue CLB --formula C6H5Cl \
  --count 100 --density 1.098 --output simulations/example_clb 2>&1 | tee run-all.log
```

`relax` starts `stage_01_quench` from 300 K velocities for every atom (`RUN/warm_start/`; disable
with `--no-warm-start`). Use `--stop-after prepare` (or `relax`, `relax-internal-T`) to pause for inspection, then
rerun the command (the preparation arguments may be omitted once `preparation.json` exists).

`relax-internal-T` (`tools/relax_internal_T.py`) removes excess intramolecular
kinetic energy left by relaxation: each 0.5 ps cycle keeps molecular centre-of-mass
velocities, redraws motion relative to each centre of mass at the bath temperature, and
continues from the binary checkpoint with the stage_04 card unchanged. It stops when the
tail-mean internal temperature is within 3 K of the target (at most 10 cycles); per-cycle
provenance is written to `sandbox.trunk/relax_internal_T.json` and
`sandbox.trunk/velocity_MM.source`. `thermalize` then starts from the last relax-internal-T cycle.

The final command checks preparation for thermalization (20 ps pilot, 10 ps extensions within a 120 ps budget, then a 10 ps check at production coupling: 0.2 fs, 0.1 ps thermal and pressure coupling); remove `--dry-run` to execute it. For mixtures, solutions and published models (e.g. TIP3P water), `--dynemol-ff DIR --component RES PDB COUNT [--center RES]` uses a Dynemol-ready force field instead of AmberTools (user guide §5.6). When the production check passes, `RUN/production_input/` holds the complete input of a production run (card, final coordinates and box, velocities, force field); adjust the run length in its `card.inpt` and run Dynemol there. Use `--help` for each CLI. Successful execution does not establish physical equilibration.

## Tests

Run offline unit tests from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test*.py' -v
```

Some retained scripts have standalone `main()` functions and are not executed by unittest discovery. See `docs/test_inventory.md` for the categories and prerequisites. Run tests requiring historical datasets or external executables only with the appropriate fixtures and in a disposable working directory. Do not run development scripts against live simulation outputs.

## Development status

Test 41: preparation and four-stage preliminary relaxation completed (31.01 ps); isolated improper torsion energy/force validation passed; binary continuation metadata recorded. Additional thermalization is in progress in the original working environment. Internal temperature and potential energy had not converged at the end of preliminary relaxation. Full AMBER equivalence and the deferred 1–4 LJ issue are not established. See `docs/README_improper_export.md` and `docs/known_issues.md`.

This is a development snapshot, not a production-certified release. No license has been selected; review rights to documentation and molecular reference data before public distribution.
