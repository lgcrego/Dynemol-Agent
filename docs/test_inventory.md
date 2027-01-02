# Test inventory

All paths are under `tests/`. Every `test_*.py` file holds tests that pytest collects
(`python3 -m pytest -q tests`, 283 tests; `unittest discover` finds only the 159 written as
`unittest` classes). The scientific validation scripts (`validate_*.py`) are run explicitly and need the
local Dynemol environment. Tests removed in the
December 2026 cleanup (Kalman filter, adaptive and multiscale controllers, interventions,
replay) are available at the git tag `pre-cleanup`.

## Automated unit tests

| File | Covers |
|---|---|
| `test_agent_restart.py` | binary coordinate restart metadata and validation |
| `test_charge_normalization.py` | MOL2 charge normalization |
| `test_check_env.py` | `dynemol-agent check-env`: packages, programs and launcher found or missing |
| `test_error_messages.py` | failure messages: PDB checks, existing output, override lookup, CLI block without traceback |
| `test_frcmod_diagnostics.py` | supplementary frcmod handling and diagnostics |
| `test_improper_export.py` | Amber improper export to Dynemol format (real ParmEd test skipped without ParmEd) |
| `test_liquid_workflow.py` | liquid preparation |
| `test_prepare_dynemol.py` | Mode 2: PSF/PRM readers, type order, parameter coverage, charge, box, centred solute, mixture card, required chemical symbols, symbol/mass agreement, shifted columns, Packmol error text, cutoff and damping options, dissociative water (HOH) checks |
| `test_psf_geometry.py` | Mode 2 without a PDB: elements from PSF masses, bonds, net charge, refusal of united atoms, bondless PSFs and fragments, `--component RES COUNT` parsing, preparation with a built species; acetonitrile (C≡N) and water built with RDKit (skipped without RDKit) |
| `test_smiles.py` | Mode 1 starting geometry from SMILES: glycerol PDB/SDF with elements, canonical SMILES, refusal of unreadable SMILES, fragments and charged molecules (RDKit; skipped without it) |
| `test_static.py` | source check: no function assigns a name the module imports (would make the module unusable in that function) |
| `test_prepare_structure.py` | Mode 2 with `--structure`: species, counts and box from the file, no packing; `--component` must match; consecutive species blocks; every molecule repeats its template; box vs cutoff; CRYST1 required |
| `test_production_check_rerun.py` | repeated production check: numbering, recorded updates, earlier checks kept, cutoff vs box, figure; `--extend` before the check (extensions, new thermalized state, no check when the window fails, whole extensions only) |
| `test_production_input.py` | production input: written only after a passed check, final instant, element fields, box, never overwrites |
| `test_relax_internal_T.py` | internal-temperature reset, warm start, wiring into `relax` |
| `test_rolling_assessment.py` | trailing-window screening across segments |
| `test_run_all.py` | `run-all` phase order, resume and stop behaviour; same SMILES on resume; launcher required before any work |
| `test_thermalization.py` | pilot, extensions, budget, production check (internal T judged with the window: 30 ps mean, jump guard, drift) |
| `test_thermal_groups.py` | DWFF water mixed with ordinary molecules: thermal groups (water atoms as groups) in topology, warm start, internal-T reassignment (water untouched), metadata `thermal_groups`, rolling window; pure DWFF has no internal motion |
| `test_conserved_dof.py` | Dynemol's `conserved_dof` in the temperature normalization: atomic 3N − 3, molecular split, older runs without it, invalid values |
| `test_framework.py` | framework geometry and chemistry: cell reading (PDB, CIF, XYZ), orthorhombic cell search, periodicity, bond graph, symmetry classes, fragment cutting (imine caps, keto-enamine exocyclic double bonds), connectivity bond types (nitriles, alkynes, allene, CO₂, fused rings, odd rings: pyrrole, thiophene, porphyrin), paired GAFF2 types, per-atom types copied from antechamber's typing of a porphyrin fragment (DhaTph-COF, real data), bonded-term coverage, COF parameter sets (the shipped imine, azine and porphyrin sets, their match on the real DhaTph types, paired-type breaks (the DhaTph porphyrin), reading checks and overlaps, torsion selection, frcmod rewrite on TAPB-PDA's real parmchk2 output), layer waves and --expand-cell, torsion and ring-tilt changes, local-geometry change |
| `test_framework_prepare.py` | `prepare-framework` end to end with model AmberTools and Dynemol: charge convergence, AM1-BCC chain, relax and recharge, iteration, warnings, stops (type change, missing launcher, unsupported elements), LEaP's error reasons and the cause of missing parameters, the COF parameter record (on by default, --no-cof-parameters), --expand-cell (applied, recorded, checked), parameterization notes kept through the recharge passes, input-geometry and another-pass notes |
| `test_framework_thermalize.py` | framework NVT route (engine mocked): window screening of temperature and potential energy, pilot, extensions, budget, repeated production check, broken-bond stop, no overwrite, `run-all` dispatch and hand-off |
| `test_extended_equilibration.py` | NPT screening on synthetic runs: equilibrated, hot internal temperature, atomic, inconsistent kinetic energy, legacy (no metadata), frozen atoms, too short |
| `test_workflow_history.py` | workflow history saved and reloaded unchanged |
| `test_thermal_analysis.py` | `summarize_stage` on synthetic stages: thermal statistics for molecular and atomic thermostats, legacy stages without metadata, the DYN-007 guard for frozen atoms |
| `test_visualization.py` | workflow figures from a synthetic two-stage run: stage time spans, the figure set per thermostat mode, non-contiguous stages refused |

## Scientific validation

- `validate_agent_restart_runtime.py`
- `validate_improper_forces.py` (run from inside `tests/`; it imports `test_improper_export`)
- `validate_restart_continuity.py`
