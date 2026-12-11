# Dynemol-Agent

Python framework for preparing, executing, validating and controlling classical molecular dynamics simulations with the Dynemol Fortran engine. Development snapshot: Test 41 (chlorobenzene), December 2026.

## Architecture

- `tools/`: molecular packing and GAFF parameterization, force-field export, simulation preparation and execution, binary continuation, workflow history, physical and statistical analysis, Kalman filtering, adaptive and multiscale controllers, and advisory/intervention experiments.
- `tests/`: offline unit and regression tests, dataset-dependent diagnostics and scientific runtime validation scripts. `tests/fixtures/clb_impropers/` contains the AMBER reference topology and coordinates.
- `molecules/`: molecular templates and supplementary parameters, including the DMS override.
- `docs/`: engine guide, protocol, known issues, controller and force-field notes, and historical replay results.
- `README.txt`: historical advisory-policy development note.

Historical development scripts that depend on old simulation directories are archived locally in `legacy_tests/` and excluded from Git. Generated `simulations/` and `downloads/` also require a separate backup.

## Installation

Use Python 3.11 and a virtual environment. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

NumPy and ParmEd versions reflect the known Test 41 environment; other dependency versions should be recorded from the working installation. Do not replace a functioning environment merely to create the repository. RDKit supports molecular structure generation, Matplotlib visualization, and SciPy relaxation/statistical analysis.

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
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow quench \
  --output simulations/example_clb --dry-run
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow quench \
  --output simulations/example_clb
OPENBLAS_NUM_THREADS=1 python -m tools.liquid_workflow thermalize \
  --output simulations/example_clb --dry-run
```

`quench` (internal quench, `tools/internal_quench.py`) removes excess intramolecular
kinetic energy left by relaxation: each 0.5 ps cycle keeps molecular centre-of-mass
velocities, redraws motion relative to each centre of mass at the bath temperature, and
continues from the binary checkpoint with the stage_04 card unchanged. It stops when the
tail-mean internal temperature is within 10 K of the target (at most 10 cycles); per-cycle
provenance is written to `sandbox.trunk/internal_quench.json` and
`sandbox.trunk/velocity_MM.source`. `thermalize` then starts from the last quench cycle.

The final command checks preparation for the autonomous thermalization workflow; remove `--dry-run` to execute it. The autonomous protocol is distinct from the manually extended Test 41 equilibration run. Use `--help` for each CLI. Successful execution does not establish physical equilibration.

## Tests

Run offline unit tests from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test*.py' -v
```

Some retained scripts have standalone `main()` functions and are not executed by unittest discovery. See `docs/test_inventory.md` for the categories and prerequisites. Run tests requiring historical datasets or external executables only with the appropriate fixtures and in a disposable working directory. Do not run development scripts against live simulation outputs.

## Development status

Test 41: preparation and four-stage preliminary relaxation completed (31.01 ps); isolated improper torsion energy/force validation passed; binary continuation metadata recorded. Additional thermalization is in progress in the original working environment. Internal temperature and potential energy had not converged at the end of preliminary relaxation. Full AMBER equivalence and the deferred 1–4 LJ issue are not established. See `docs/README_improper_export.md` and `docs/known_issues.md`.

This is a development snapshot, not a production-certified release. No license has been selected; review rights to documentation and molecular reference data before public distribution.
