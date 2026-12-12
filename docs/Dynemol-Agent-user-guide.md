# Dynemol-Agent — User guide

**Documentation for the v0.1.0 development milestone · December 2026**

DynEMol research group · Department of Physics · Universidade Federal de Santa Catarina (UFSC)

> Scope: classical molecular dynamics of neutral, fully flexible molecular liquids, with physics-informed adaptive thermalization. This is a research prototype, not a guarantee of thermodynamic equilibrium. This guide was checked against the archived source-audit snapshot preceding v0.1.0 and the reported successful 114-test recovery run; the private remote commit itself was not independently inspected.

## Contents

1. [Overview](#1-overview)
2. [Installation and environment](#2-installation-and-environment)
3. [Repository organization](#3-repository-organization)
4. [Quick start: chlorobenzene](#4-quick-start-chlorobenzene)
5. [Molecular preparation and force fields](#5-molecular-preparation-and-force-fields)
6. [Preliminary relaxation](#6-preliminary-relaxation)
7. [Adaptive thermalization](#7-adaptive-thermalization)
8. [Physical and statistical assessment](#8-physical-and-statistical-assessment)
9. [Budget extension and intervention](#9-budget-extension-and-intervention)
10. [Analysis and visualization](#10-analysis-and-visualization)
11. [Inputs, outputs and restart semantics](#11-inputs-outputs-and-restart-semantics)
12. [Python interfaces and module map](#12-python-interfaces-and-module-map)
13. [Validation and troubleshooting](#13-validation-and-troubleshooting)
14. [Production, reproducibility and limitations](#14-production-reproducibility-and-limitations)
15. [Further documentation](#15-further-documentation)

## 1. Overview

Dynemol-Agent is a Python orchestration and analysis layer for the [Dynemol Fortran simulation engine](https://github.com/lgcrego/Dynemol). It prepares molecular systems, invokes external tools, organizes MD stages, validates outputs, estimates thermal and statistical properties, and selects continuation durations within a specified computational budget. Dynemol itself performs force evaluation and integration of the equations of motion. AmberTools supplies GAFF2 parameterization; Packmol generates initial configurations; ParmEd reads Amber topologies for conversion.

The scientific objective is to reduce manual supervision without replacing physical judgment with a fixed simulation duration. In particular, a molecular thermostat can regulate center-of-mass motion while internal molecular degrees of freedom remain far from equipartition. The agent treats these temperatures separately and does not use a filtered trend alone to certify equilibrium.

```mermaid
flowchart TD
    A[Single-molecule structure] --> B[AmberTools / ParmEd / Packmol]
    B --> C[Validated inputs and manifest]
    C --> D[Four-stage preliminary relaxation]
    D --> E[Standard pilot and calibration]
    E --> F[Completed MD segment]
    F --> G[Execution validation and physical assessment]
    G --> H{Boundary decision}
    H -->|Continue within budget| I[Select next segment duration]
    I --> F
    H -->|Screening pass| J[Researcher reviews production readiness]
    H -->|Budget exhausted| K[Review and authorize extension]
    H -->|Validation failure| L[Diagnose and preserve evidence]
```

Stages A (preparation), B (preliminary relaxation) and C (thermalization) are implemented as explicit workflows. Production MD and system-specific physical analysis (Stages D/E) remain researcher-directed. The engine supports additional electronic and QM/MM capabilities, but this guide does not imply that these are autonomously managed by v0.1.0.

## 2. Installation and environment

### 2.1 Prerequisites

Linux, Bash, Git, Python 3.11 (development environment), an independently built compatible Dynemol executable and launcher, AmberTools24, and Packmol with periodic packing support (21.2.3 used during development). The engine must support the agent coordinate checkpoint interface and effective thermal metadata. See the separate [Dynemol engine guide](Dynemol_user_guide.pdf) for building the Fortran engine; verify your actual engine branch and compiler requirements. The engine guide describes its master branch, not necessarily the agent-tested SingleNode build.

Clone the private repository using an authorized GitHub account:

```bash
git clone https://github.com/lgcrego/Dynemol-Agent.git
cd Dynemol-Agent
git checkout v0.1.0
```

For ongoing development use `git switch main` instead of checking out a detached tag. All subsequent commands assume the repository root and Bash.

### 2.2 Python environment

For a new installation (do not recreate an existing working environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Verified versions at the milestone:

| Dependency | Version | Role |
|---|---|---|
| NumPy | 2.4.1 | Numerical arrays and linear algebra |
| ParmEd | 4.3.1 | Amber topology reading and conversion |
| SciPy | 1.17.0 | Statistical and relaxation analysis |
| Matplotlib | 3.10.8 | Figures |
| RDKit | Optional, not installed in verified environment | SMILES-to-structure generation |

RDKit is required only when invoking the optional structure generator. Install it separately if needed, record its version, and validate its outputs. It is not required for the supplied molecular PDBs or the verified 114-test suite.

### 2.3 External programs

Example development workstation setup; adapt the paths to your installation:

```bash
source "$HOME/programs/amber24/amber.sh"
export PATH="$HOME/programs/packmol/packmol-21.2.3:$PATH"
unset PYTHONPATH
source "$HOME/.venv/bin/activate"  # or the project .venv created above
export OPENBLAS_NUM_THREADS=1
command -v python3 packmol antechamber parmchk2 tleap
python3 -m pip show numpy ParmEd scipy matplotlib
```

The `unset PYTHONPATH` avoids importing AmberTools' bundled Python packages in place of the intended virtual environment. Preserve other environment settings required by your engine. Set OpenMP threads according to your machine or allocation; `OPENBLAS_NUM_THREADS` is not the Dynemol OpenMP setting.

The default launcher is `~/bin/run-SN.sh`. It must run synchronously from the stage directory, accept the optional `preview` argument when using preview, preserve the agent environment variables, return a meaningful exit status and produce native Dynemol outputs. A scheduler submission command that returns before MD completes is not a drop-in replacement. Confirm the launcher file exists and test it on a disposable run before starting a long workflow.

### 2.4 Installation check

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test*.py' -v
python3 -m tools.liquid_workflow --help
python3 -m tools.pilot_workflow --help
```

The v0.1.0 original and fresh-clone environments both reported 114 passing tests without skips. This checks the Python baseline, not the availability or physics of every external executable. If the real ParmEd test is skipped, check the active Python interpreter rather than accepting the skip as a full validation.

## 3. Repository organization

| Path | Purpose |
|---|---|
| `tools/` | 40 Python modules implementing preparation, execution, analysis and control |
| `tests/` | Regression tests and explicit scientific validation scripts |
| `tests/fixtures/` | Reference topologies and coordinates, including CLB impropers |
| `molecules/` | Molecular inputs (ACN, BUT, CLB, CYH, DMS, ETO, GOL, WAT), selected SDFs and DMS parameter override |
| `docs/` | Engine guide, methods notes, known issues and replay reports |
| `requirements.txt` | Verified Python dependencies |
| `simulations/` | Local generated simulation directories; excluded from Git |
| `replay_*.json` | Archived controller replay reports, not executable checkpoints |

Historical scripts were archived outside the active repository. The tracked WAT structure does not imply support for autonomous dissociative-water preparation. The neutral GAFF2 liquid workflow has a narrower scope than the engine.

## 4. Quick start: chlorobenzene

The following commands reproduce the intended standard workflow for a **new** chlorobenzene system (100 molecules, 300 K, 1 atm, initial reference density 1.098 g/cm³). Use a fresh directory; do not overwrite Test 41 or a running simulation. The example uses the shipped PDB and default launcher. It is a source-checked command sequence, not a newly executed end-to-end benchmark.

```bash
RUN=simulations/clb_tutorial
LAUNCHER="$HOME/bin/run-SN.sh"
mkdir -p simulations
python3 -m tools.liquid_workflow prepare \
    --molecule molecules/CLB.pdb --residue CLB --formula C6H5Cl \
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
python3 -m tools.liquid_workflow relax --output "$RUN" --launcher "$LAUNCHER"
python3 -m tools.visualization "$RUN/relaxation"
python3 -m tools.liquid_workflow thermalize --output "$RUN" \
    --launcher "$LAUNCHER" --dry-run
```

The thermalization dry run checks the proposed pilot preparation without running MD or creating the real thermalization output. Launch only after reviewing Stage B and the dry-run report:

```bash
set -o pipefail
python3 -u -m tools.liquid_workflow thermalize --output "$RUN" \
    --launcher "$LAUNCHER" 2>&1 | tee "$RUN/thermalization.log"
```

Review the result (these files appear after the applicable workflow finishes):

```bash
python3 -m json.tool "$RUN/thermalization/final_decision.json"
python3 -m tools.visualization "$RUN/thermalization/standard/adaptive"
```

If no adaptive segments were needed, plot the pilot history instead. These commands operate on the normal `thermalization/standard` workflow; a separately prepared fixed-duration equilibration experiment may use a different directory and policy. The historical Test 41 relaxation completed all four stages; its subsequent physical equilibration was not established by the release unit tests.

## 5. Molecular preparation and force fields

### 5.1 Structure requirements

Supply a single neutral molecular residue with explicit hydrogen atoms and element columns, appropriate bonding and chemically reasonable geometry. Use a three-character uppercase residue identifier beginning with a letter and followed by two uppercase letters or digits, not `HOH` (reserved for a specialized water representation). Check connectivity, stereochemistry and charge independently. The liquid preparation routine uses GAFF2, AM1-BCC charges, net charge zero and multiplicity one. It does not implement a general charged, radical, reactive or mixture preparation interface.

Optional structure generation (requires RDKit):

```bash
python3 -m tools.smiles_to_pdb --smiles 'CCO' --residue ETO \
    --output simulations/generated_molecules --seed 12345
```

This creates PDB and SDF files with explicit hydrogen atoms using ETKDGv3 embedding and MMFF94 optimization. It validates connectivity and refuses to overwrite existing outputs. MMFF94 here is for initial geometry, not the GAFF2 MD force field.

### 5.2 Preparation command reference

| Option | Meaning / default |
|---|---|
| `--molecule` | Required single-molecule PDB path |
| `--output` | Required new simulation directory |
| `--residue` | Required residue identifier |
| `--density` | Required starting density in g/cm³ |
| `--count` | Molecule count; 100 |
| `--temperature` | K; 300 |
| `--pressure` | atm; 1 |
| `--tolerance` | Minimum intermolecular packing separation in Å; 2 |
| `--seed` | Packmol seed; 12345 |
| `--formula` | Optional composition check (e.g. `C6H5Cl`) |
| `--frcmod` | Explicit supplementary parameters; repeat in load order |

Although temperature and pressure are command-line options, the current liquid preparation and adaptive driver explicitly require 300 K and 1 atm. The molecule count must be between 2 and 9,999 and the packing seed between 1 and 2,147,483,647. The cubic box side is calculated as `(N M 10^24 / (rho N_A))^(1/3)` Å, with molar mass M in g/mol and density rho in g/cm³. The code rounds the side to 0.001 Å and currently requires 20 < side < 100 Å (10 Å cutoff and reader limitations). Total atom count must fit the PDB serial field (≤99,999). Initial packing density is not an experimental prediction.

### 5.3 Parameterization sequence

1. Sanitize the single-molecule PDB for Antechamber (element symbols and atom names must not be confused with GAFF types).
2. Generate GAFF2 MOL2 and supplementary parameters using Antechamber and parmchk2. The charge-normalization routine corrects small numerical net-charge residuals and records the operation; it is not a substitute for valid electronic-state specification.
3. Load GAFF2, the generated frcmod, and explicit user overrides in LEaP; produce Amber prmtop/inpcrd. Inspect warnings even when LEaP reports zero errors. `ATTN` parameter flags stop preparation.
4. Read topology using ParmEd; validate composition, masses, charge, residue identity and atom count. Export Dynemol PSF, PRM and a typed PDB template.
5. Pack identical molecules with periodic Packmol packing; convert to Dynemol PDB formatting; validate molecule identity, atom order, coordinates and minimum-image separation.
6. Write and validate the MD card and save SHA-256 hashes and provenance in `preparation.json`.

### 5.4 Explicit force-field overrides

For a molecule requiring independently validated additional parameters, use the repeatable `--frcmod` option. For example, a fresh DMSO preparation can use:

```bash
python3 -m tools.liquid_workflow prepare --molecule molecules/DMS.pdb \
    --residue DMS --formula C2H6OS --density 1.0955 \
    --frcmod molecules/DMS.frcmod --output simulations/dms_tutorial
```

The override is copied into the run and hashed; the agent does not invent parameters to resolve conflicts. Conflicting bonded parameters for identical canonical atom types cannot be represented in the existing type-based Dynemol mapping. Inspect the original topology and parameter provenance instead of silently averaging terms or disabling validation.

### 5.5 Proper and improper torsions

Periodic Amber impropers are exported separately from proper dihedrals (`!NIMPHI` versus `!NPHI`). The converter accounts for the GAFF reader's ordering permutation and distinct parameter-matching symmetry. The supported improper scope is nonnegative finite force constants, positive integral periodicities, phases within 0.001° of multiples of 180°, and at most five terms. Harmonic impropers, CMAP, Urey–Bradley and additional unsupported terms are rejected. Proper 1–4 scaling is checked separately; impropers do not define scaled 1–4 pairs. See [improper export notes](README_improper_export.md) and [known issues](known_issues.md), especially DYN-001 on explicit 1–4 LJ parameters. Do not claim unrestricted Amber equivalence.

## 6. Preliminary relaxation

`python3 -m tools.liquid_workflow relax --output RUN` verifies the preparation hashes and executes four sequential stages with a Berendsen thermostat/barostat. The prescribed settings are specific to this prototype and are not universal optimum couplings.

| Stage | Duration (ps) | Steps | dt (fs) | Thermal coupling (ps) | Pressure coupling (ps) |
|---|---:|---:|---:|---:|---:|
| `stage_01_quench` | 0.01 | 1,000 | 0.01 | 0.00005 | 0.00005 |
| `stage_02_relaxation` | 1 | 20,000 | 0.05 | 0.001 | 0.001 |
| `stage_03_density` | 10 | 100,000 | 0.1 | 0.01 | 0.0005 |
| `stage_04_stabilize` | 5 | 50,000 | 0.1 | 0.01 | 0.005 |
| Total | 16.01 | 171,000 | varies | — | — |

The log and frame strides are 100 and 1,000 integration steps. The time step is `1000*(t_f-t_i)/n_t` in fs when card times are in ps. Each stage has its own card, input structure, force-field files and outputs. The first starts from PDB coordinates; subsequent managed stages require the full-precision checkpoint and velocities. Execution validation precedes progression. The preparation card uses PBC, a 10 Å cutoff, Wolf damping 0.25, GAFF input and fully flexible species. See the engine guide for native syntax.

A successful preliminary workflow means all four segments passed execution validation, not that the liquid has reached equilibrium. Very short quench segments and aggressive coupling are preparatory measures, not production settings. Inspect intermolecular contacts, temperatures, density, pressure, energy and structural integrity before proceeding.

## 7. Adaptive thermalization

### 7.1 Standard workflow

`liquid_workflow thermalize` verifies the four completed preliminary stages and the last full-precision endpoint, then calls `autonomous_workflow`. The standard regime uses a 20 ps pilot, a 120 ps maximum total budget (including the pilot), a 0.2 fs time step, 0.1 ps thermal coupling, 0.05 ps pressure coupling, log stride 100 and frame stride 1,000. The maximum is 600,000 integration steps; the pilot consumes 100,000. The standard policy does not automatically change the physical regime.

The pilot calibrates the statistical model from its own observations. The adaptive phase evaluates completed segments using rolling raw-data screening, a streaming Kalman trend estimate and multiscale diagnostics. The standard segment durations are 5, 10 and 20 ps. At each boundary, the controller chooses a full segment that fits the authorized budget or stops. Unused time may remain if the next complete segment does not fit. A diagnostic estimate of additional time is not authorization to extend the run.

### 7.2 Start from an existing native endpoint

For a compatible, completed and validated classical MD segment, the high-level standard workflow is also available directly:

```bash
python3 -m tools.autonomous_workflow \
    --restart-from "$RUN/relaxation/stage_04_stabilize" \
    --output simulations/clb_standard_new \
    --forcefield input.prm CLB.psf --launcher "$LAUNCHER" --dry-run
```

Remove `--dry-run` to execute. Force-field arguments are basenames in the source directory. The output must not exist. For an existing source outside the liquid workflow, verify that the engine outputs, thermal metadata, restart state and force-field inputs meet the same requirements.

### 7.3 Configurable pilot workflow

The lower-level pilot interface allows an explicitly selected budget and windows:

```bash
python3 -m tools.pilot_workflow \
    --restart-from "$RUN/relaxation/stage_04_stabilize" \
    --output simulations/clb_pilot_new --forcefield input.prm CLB.psf \
    --pilot-ps 20 --maximum-time-ps 120 \
    --assessment-window-ps 20 --calibration-window-ps 20 \
    --launcher "$LAUNCHER" --dry-run
```

Alternatively use `--input-dir` for prepared card, PDB, velocities and force-field inputs. These two source options are mutually exclusive. This lower-level route does not necessarily impose the standard regime's physical settings; review the source card and preflight report. Durations must be compatible with the integration and output grids. `adaptive_workflow` is available for branching from a uniquely identified completed stage in a saved workflow history (`--source`, `--seed-stage`, `--output`, `--forcefield`, `--calibration auto|legacy`, `--maximum-time-ps`, `--assessment-window-ps`, `--calibration-window-ps`, `--launcher`, `--dry-run`). Legacy calibration requires the historical calibration file; prefer automatic calibration for a new compatible pilot. Always give explicit paths rather than relying on historical test defaults.

### 7.4 Interpret the final decision

| Action | Meaning | User response |
|---|---|---|
| `continue` | More sampling needed; next full segment authorized | Allow workflow to proceed |
| `passes_screening` | All required conventional criteria passed | Review physical observables before production |
| `stop_budget` | Next full segment would exceed budget | Inspect outstanding criteria; authorize more time only if justified |
| `stop_validation` | Numerical, metadata or physical validation failed | Diagnose; do not blindly resume |

The controller also applies raw density limits of 0.3–1.5 g/cm³ by default. These are prototype guardrails, not physical acceptance ranges for every liquid. A liquid outside these bounds is not supported by the unmodified standard policy even if its density is physically reasonable.

## 8. Physical and statistical assessment

### 8.1 Kinetic temperature and equipartition

The thermal description is read from the engine's `log.trunk/thermal_metadata.dat`: thermostat algorithm and type, active atoms and molecules, thermostat and atomic degrees of freedom. In a molecular thermostat, the reported thermostat temperature corresponds to center-of-mass motion, not necessarily all atomic motion. If the metadata and active kinetic energy are verified, the agent reconstructs temperatures from equipartition:

- `T_atomic = 2 K_atomic / (f_atomic k_B)`.
- `K_com = f_com k_B T_com / 2`.
- `K_internal = K_atomic - K_com`.
- `T_internal = 2 K_internal / ((f_atomic - f_com) k_B)` when the internal degrees of freedom are positive.

For a fully flexible unconstrained system with N atoms and M molecules, the supported molecular convention uses `f_atomic = 3N` and `f_com = 3M`; the internal quantity includes rotational and vibrational motion. Use the effective degrees of freedom reported by the engine, not a guessed constraint correction. Atomic thermostats require consistency of reported and reconstructed temperatures. Missing or unverified thermal metadata prevents an authoritative screening pass. Legacy analysis is explicitly distinguishable from a fully verified result.

### 8.2 Conventional screening

The code uses equal-size nonoverlapping blocks, block means, estimated standard errors and linear drift across block centers. The default stage assessment uses the last half of the stage, five blocks and at least 1 ps per block; rolling assessment combines compatible raw observations in a configurable window (20 ps in the standard workflow). Do not treat individual MD samples as independent.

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

### 8.3 Kalman inference and multiscale scheduling

The streaming estimator tracks levels and rates for five observables: center-of-mass temperature, internal temperature, density, pressure and potential energy per molecule (eV/molecule; see `kalman_analysis.py` for ordering). It normalizes observations, estimates measurement covariance from calibration and adapts process noise using innovation diagnostics. It saves its state, covariance, adaptation state and settings for consistent continuation. Filtering is a trend diagnostic, not a replacement for physical validation or raw statistical screening.

The multiscale controller preserves the local 5 ps trend and separately examines 20/40 ps trends and up to 80 ps fitting windows. It uses compatible, nonoverlapping historical block means, resetting on physical-regime changes or incompatible histories. The long-term diagnostic uses approximate HAC slope intervals and compares constant, linear and fixed-target exponential fits. Extrapolation is withheld when fit quality, identifiability, residual correlation, cross-window consistency or target-crossing checks fail. Supported estimates concern entry into a temperature band, not the full equilibrium time.

The scheduling hierarchy is important: validation and raw-density bounds first; conventional screening determines termination; only outstanding criteria influence lag selection; the shortest requested lag wins. Local departures prompt earlier reassessment; clear long-term approach far from the target may justify a longer segment. Insufficient history retains the missing-duration rule. The normal lag is used when evidence is unresolved. Fine mode uses 2.5/5/10 ps lags, but is never entered automatically. See [multiscale controller notes](README_multiscale_controller.md) and [relaxation analysis](README_relaxation_analysis.md) for assumptions and retrospective evidence.

## 9. Budget extension and intervention

### 9.1 Extend a completed budget-limited workflow

The resume tool extends a completed, consistent `stop_budget` pilot/adaptive workflow **in place**. It is not a general crash-recovery tool. Pass the inner `standard` directory containing `pilot_config.json`, `pilot/`, `adaptive/` and `final_decision.json`, not the outer thermalization directory.

```bash
REGIME="$RUN/thermalization/standard"
python3 -m tools.resume_workflow --workflow "$REGIME" \
    --additional-ps 20 --dry-run
```

After reviewing the preflight, repeat without `--dry-run`. Alternatively specify `--additional-steps 100000` (20 ps at 0.2 fs); do not combine the two options. The default extension is 20 ps. The new maximum is measured from the actual completed boundary and must exceed the previous maximum. The tool verifies stage timing, physical settings, force fields, saved diagnostics, raw observations and filter checkpoint. It archives the old final decision and uses an exclusive `resume_in_progress.json` marker to prevent simultaneous extensions. Do not remove this marker to bypass a failed resume. Preserve the original data and investigate.

Resume retains the saved physical regime and calibration, while the currently installed controller policy governs future decisions. Record the software revision before an extension. Inspect the inner regime's updated final decision; the outer autonomous summary is not automatically rewritten by this tool.

### 9.2 Explicit intervention

Thermal stagnation is advisory in the standard workflow. Changing timestep, coupling or thermostat is a scientific intervention, not a budget extension. A new branch must have a distinct output directory and independent assessment history. The prescribed fine-regime interface is:

```bash
python3 -m tools.intervention_workflow \
    --restart-from /path/to/validated/stage \
    --calibration-file "$REGIME/adaptive/automatic_calibration.json" \
    --output simulations/clb_fine_experiment \
    --forcefield input.prm CLB.psf --maximum-time-ps 22.5 \
    --launcher "$LAUNCHER" --dry-run
```

This experimental interface uses a 5 ps pilot, 0.1 fs timestep, 0.1 ps thermostat/barostat coupling, log stride 200, frame stride 1,000 and fine lags of 2.5/5/10 ps. Previous calibration supplies provisional scales, not a merged trajectory or restored filter. The legacy `intervention_branch --standard REGIME --output NEW --dry-run` planner replays the old eligibility policy and may reject the history if no eligible boundary exists. It is retained for explicit experiments, not the normal automatic controller.

## 10. Analysis and visualization

### 10.1 Raw workflow plots

```bash
python3 -m tools.visualization "$RUN/relaxation" --format png --dpi 300
python3 -m tools.visualization "$REGIME/pilot" --format pdf
python3 -m tools.visualization "$REGIME/adaptive" --format png
```

The input is a directory containing `workflow_history.json`, not an arbitrary simulation parent. Figures are saved under its `analysis/` subdirectory; rerunning may replace figures of the same name. Completed stages are plotted with cumulative time and stage boundaries. Missing data may be omitted with warnings. The raw nuclear and thermodynamic logs may have different sample grids; respect those grids. Thermal reconstruction requires verified metadata. If no completed adaptive stages exist, use the pilot history instead.

### 10.2 Temperature dynamics and Kalman diagnostics

For compatible completed histories with uniform observation intervals:

```bash
python3 -m tools.temperature_dynamics "$REGIME/adaptive" \
    --output simulations/clb_temperature_analysis --max-lag 20 --compare-kalman
python3 -m tools.kalman_visualization "$REGIME/adaptive" --segmented
```

`temperature_dynamics` supports a cumulative `--start` time and analyzes correlations and running means; omit `--compare-kalman` when saved filter data are unavailable. A new output directory is required. The segmented visualization reads saved adaptive segments rather than rerunning the filter. For exploratory offline filtering, use the commands below; review each module's `--help` for its output options:

| Module | Interface and purpose |
|---|---|
| `kalman_analysis` | `WORKDIR [--allow-archived-validation]`: observation loading and trend analysis |
| `kalman_noise` | `WORKDIR [--allow-archived-validation]`: noise diagnostics |
| `kalman_replay` | `WORKDIR --averaging 0 0.5 1 --L 2 5 10`: retrospective parameter sweep |
| `kalman_adaptive` | `WORKDIR --averaging 0 0.5 1 --L 5`: adaptive noise experiments; optional `--diagonal-R` |
| `kalman_visualization` | `WORKDIR --averaging 0 --L 5`: visualization of replay; optional `--segmented` for saved results |

Archived-validation options are for retrospective analysis; never use them to certify a live run that failed validation.

### 10.3 Replay saved relaxation histories

```bash
python3 -m tools.replay_relaxation \
    "$REGIME/pilot/workflow_history.json" \
    "$REGIME/adaptive/workflow_history.json" \
    --target 300 --output simulations/clb_relaxation_replay.json
python3 -m tools.autonomous_workflow \
    --replay "$REGIME/adaptive/workflow_history.json"
```

The first command replays multiscale diagnostics at saved boundaries without running MD; the second audits legacy stagnation advice. Do not supply duplicate history snapshots or mix standard and intervention branches. `validate_relaxation_histories SOURCE_DIR --output REPORT.json` supports recognized historical layouts/archives; examine its results for omitted histories. Archived replay is conditional on the existing trajectories and does not measure savings from counterfactual segment choices.

## 11. Inputs, outputs and restart semantics

The standard liquid directory is organized as follows (selected files, not exhaustive):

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
  thermalization/
    final_decision.json          outer summary after standard workflow
    standard/
      pilot_config.json
      final_decision.json
      pilot/
        workflow_history.json
        stage_00_pilot/
      adaptive/
        adaptive_config.json
        automatic_calibration.json
        workflow_history.json
        final_decision.json
        seed_checkpoint.json
        seed_kalman.csv
        ... completed adaptive stage directories ...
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
| `launcher_run.log` / `launcher_preview.log` | Captured launcher console output |
| `log.trunk/MM_log.out` | Native MM execution log |
| `log.trunk/thermal_metadata.dat` | Effective thermal degrees of freedom and thermostat type |
| `ancillary.trunk/nuclear_dyn.dat` | Nuclear temperature and energies |
| `ancillary.trunk/thermodynamics.dat` | Thermodynamic series including density and pressure |
| `frames.pdb` | Saved molecular configurations |
| `kalman.csv`, `kalman_checkpoint.json` | Saved adaptive diagnostics and filter state where applicable |

The launcher uses `AGENT=ON` and sets `AGENT_RESUME=ON` for binary input, `OFF` otherwise. The coordinate checkpoint is validated for its format, expected atom count and applicable step/checksum. Binary continuation requires matching velocities and `read_velocities=true`. The formatted PDB remains necessary for topology and atom identity. Do not substitute a rounded PDB endpoint for a missing managed binary checkpoint. Legacy PDB initialization is explicitly distinguished and may be permitted for a compatible legacy source; it is not a silent fallback for broken managed runs.

Execution validation checks logs, numerical values, step grids, final frame, velocity and restart artifacts. It is not a guarantee of bitwise continuous trajectories or equilibrium. The Test 34 controlled restart experiment established binary transfer and matching initial potential at the tested boundary, not identical long-time trajectories; chaotic divergence and thermostat/barostat state require care.

Workflow histories contain effective cards, statuses, timing, warnings/errors, validation flags, analysis, decisions and elapsed physical time. Read the last completed record and the final decision together. Do not edit saved histories to force a pass. Absolute source paths are present in some configuration/history files; moving a run can break resume validation even when the raw data remain readable.

## 12. Python interfaces and module map

### 12.1 Low-level execution

For custom workflows, use the Python interfaces rather than constructing a stage by hand. This example assumes that `RUN` is already prepared and contains the named inputs. It launches a new calculation only if you explicitly call `run`.

```python
from pathlib import Path
from tools.dynemol import prepare_run, run
from tools.run_validation import check_run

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
# run(workdir, launcher='~/bin/run-SN.sh')
# checked = check_run(workdir)
# if not checked.ok:
#     raise RuntimeError('; '.join(checked.errors))
```

`prepare_run` assembles and validates inputs without executing MD; it requires a new directory. `write_card(template, output, updates)` changes only existing active assignments, preserves original spelling/comments and refuses overwrite. `preview(workdir, launcher=...)` invokes the actual engine in preview mode; it is not a pure dry run and must use a disposable directory separate from the real run. `run` executes synchronously and refuses to overwrite existing output artifacts. `check_run` returns validation status, warnings and errors.

For a custom continuation from a validated source, `tools.continuation.prepare_continuation(previous, workdir, forcefield_files, duration_ps=..., steps=..., system_kind='periodic')` assembles a new directory from the endpoint. Then inspect and run separately. `tools.workflow.Stage` and `run_workflow` support a prescribed multi-stage protocol. Review the source signatures and tests for advanced use; these research interfaces are not a stable public API contract.

### 12.2 Module inventory (40 modules)

| Subsystem | Modules (under `tools/`, suffix `.py` omitted) |
|---|---|
| Structure and parameterization | `smiles_to_pdb`, `pdb_utils`, `packmol`, `ambertools`, `dynemol_ff` |
| Engine integration | `dynemol`, `card_validation`, `continuation`, `run_validation` |
| Workflow orchestration | `liquid_workflow`, `workflow`, `workflow_history`, `workflow_reporting`, `pilot_workflow`, `adaptive_workflow`, `autonomous_workflow`, `resume_workflow`, `intervention_workflow`, `intervention_branch` |
| Physical analysis and decisions | `analysis`, `thermal`, `equilibration`, `controller`, `controller_lag`, `controller_trends`, `physical_controller`, `multiscale_controller`, `relaxation_analysis` |
| Kalman and noise estimation | `kalman`, `kalman_analysis`, `kalman_noise`, `kalman_adaptive`, `kalman_recalibration`, `kalman_replay`, `kalman_visualization` |
| Diagnostics and replay | `visualization`, `temperature_dynamics`, `thermostat_study`, `replay_relaxation`, `validate_relaxation_histories` |

The command-line drivers are invoked with `python3 -m tools.MODULE` from the repository root. Many modules are libraries, not CLI applications; use the source and unit tests for their functions. The legacy experiment scripts should not be mistaken for the recommended workflow entry points.

## 13. Validation and troubleshooting

### 13.1 Regression and scientific tests

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test*.py' -v
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_improper_export.py' -v
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_multiscale_controller.py' -v
```

The CLB improper fixture exercises actual Amber topology conversion when ParmEd is installed. The optional independent force test compiles the engine's dihedral routine with a test harness (requires gfortran):

```bash
python3 tests/validate_improper_forces.py /path/to/Dynemol/f_dihed.f
```

Locate the actual routine in your engine checkout. This does not imply the full Intel-dependent engine can be built with gfortran. Explicit runtime validation scripts, such as `validate_agent_restart_runtime.py` and `validate_restart_continuity.py`, run scientific calculations and are not interchangeable with inexpensive unit tests. Inspect their source/options and use independent directories. The ACN thermostat study is an experiment with prescribed ensemble settings; it is not a supported automatic intervention.

### 13.2 Troubleshooting table

| Symptom | Diagnosis / action |
|---|---|
| `ModuleNotFoundError` or ParmEd test skipped | Activate correct environment; verify `which python3`, `python3 -m pip show ParmEd`; check AmberTools `PYTHONPATH` |
| Packmol rejects PBC syntax | Check actual executable on PATH; use periodic-capable Packmol, not an older AmberTools copy |
| Antechamber typing fails | Check input element symbols, atom naming, hydrogens and connectivity; do not pass Dynemol uppercase force-field labels as GAFF element information |
| `ATTN` or LEaP failure | Inspect generated frcmod and `amber/tleap.log`; resolve parameters scientifically |
| Conflicting bonded parameters / unsupported interaction | Inspect `preparation_failure.json`, topology and provenance; use validated explicit overrides only, prepare in a new directory |
| Cell or packing check fails | Verify density, molecule count, cutoff/cell limits, molecular size and Packmol tolerance; do not suppress distance checks |
| `Prepared input changed` | Manifest hash mismatch; restore exact original inputs or prepare a new run |
| `FileExistsError` | A run/output already exists; retain it and choose a fresh directory; preview also creates artifacts |
| Launcher failure or nonfinite MD values | Inspect launcher/native logs and effective card, geometry, forces, timestep and thermostat/barostat settings |
| Final frame atom identity/order mismatch | Check actual atom identity fields, residue numbering and ordering; Dynemol PDB element field may not be reliable in output; do not bypass genuine ordering errors |
| Missing binary checkpoint or velocities | Incomplete or incompatible engine output; inspect agent support, preserve evidence, do not downgrade silently to PDB |
| Missing thermal metadata | Verify engine build and thermal mode; archived analysis does not authorize a live screening pass |
| COM temperature near 300 K, internal temperature high | Not yet equipartition; examine raw temperatures, energy and long-time drift; review further budget or separately justified intervention |
| `stop_budget` with unused time | Next full segment exceeds budget; check remaining time and authorize an explicit extension if appropriate |
| Resume rejects checkpoint/history or reports marker | Preserve files; investigate incomplete execution, path changes or mismatched settings; no general crash recovery is implemented |

## 14. Production, reproducibility and limitations

### 14.1 Before production

After `passes_screening`, review raw and filtered time series, internal and atomic temperatures, density, pressure, potential energy, molecular geometry and relevant structural observables (e.g. RDFs, orientational or conformational distributions). Compare independent replicas and assess autocorrelation and effective sample sizes for the actual scientific quantity. Select an ensemble, time step, coupling, duration and output stride appropriate for production. Prepare a new validated continuation with an explicitly chosen card; v0.1.0 does not automatically certify or launch a general production workflow. Keep the equilibration endpoint and its parameters unchanged as provenance.

### 14.2 Record and preserve

For each significant simulation, record both software commits, the engine build and launcher, external tool versions, Python environment, input checksums, parameter sources, molecular composition, seeds, ensemble, physical settings, all stage cards and outputs, budget changes and final decisions. Suggested commands (replace the engine path):

```bash
git rev-parse HEAD
git -C /path/to/Dynemol rev-parse HEAD
python3 --version
python3 -m pip freeze
command -v packmol antechamber parmchk2 tleap
```

Keep the agent repository and the Fortran repository under separate version control. Back up generated simulations, particularly binary coordinates, velocities, raw observations, stage histories and calibration/filter state, outside Git. A Git clone recovers tracked code and fixtures, not ignored simulation trajectories or locally installed executables. Verify restoration from backups and retain original paths or account for path-sensitive resume checks. Never commit access tokens, private keys or secrets in run configurations.

### 14.3 Scientific limitations

- Validation is strongest for the tested neutral, fully flexible molecular liquids; mixtures, ions, constrained systems, reactive water, arbitrary targets and nonadiabatic/QM/MM automation are not established by this release.
- Current standard adaptive driver is limited to 300 K, 1 atm and prototype density bounds. The liquid preparation interface also enforces these temperature and pressure targets.
- GAFF2 conversion rejects interactions that cannot be represented by the engine. DYN-001 explicit 1–4 LJ handling remains open; DYN-002 optimization robustness and DYN-003 PDB format are documented limitations.
- Time-series uncertainties and relaxation extrapolations are approximate. Retrospective controller audits do not establish prospective accuracy, generalization or actual computational savings.
- A successful launcher exit, numerical validation, screening pass and scientific production readiness are distinct milestones. A fixed-duration run is not necessarily equilibrated.
- Standard control changes segment duration, not force-field parameters, thermostat, timestep or budget autonomously. Intervention is explicit and experimental.
- Python regression tests do not validate all combinations of external tools and engine branches. The documented baseline passed 114 tests in the original environment and independent GitHub clone; the examples in this guide were source-checked but not newly executed against the external MD engine.

## 15. Further documentation

- [Dynemol engine user guide](Dynemol_user_guide.pdf): native engine installation, card keywords, input/output formats and background.
- [Known issues](known_issues.md) and [simulation protocol](simulation_protocol.md): engine limitations and isolated force-field numerical validation settings (not condensed-phase production settings).
- [Improper export](README_improper_export.md): torsion mapping, constraints and numerical validation.
- [History correction](README_history_correction.md): interpretation of saved stage histories.
- [Relaxation analysis](README_relaxation_analysis.md): statistical diagnostics and retrospective results.
- [Multiscale controller](README_multiscale_controller.md): integrated scheduling policy, resume semantics and replay limitations.
- [Replay summary](replay_summary_corrected.txt), [integrated replay data](../replay_integrated.json): archived research diagnostics.
- [Test inventory](test_inventory.md): development and regression-test organization.

For questions or bug reports, include the agent and engine commit hashes, exact command, effective card, relevant validation errors and a minimal reproducible example. Do not publish confidential structures or credentials. Keep this guide updated when changing supported regimes, command-line options, file schemas, defaults or validation policy.
