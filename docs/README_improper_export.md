# Periodic GAFF2 improper export — Test 41

This candidate is based on the user-supplied `dynemol_ff(1).py`. Only the Python converter is replaced; no original Dynemol Fortran source is included or modified. Existing controller code is untouched.

## Scope and mapping

- Periodic Amber impropers represented by `Dihedral.improper` are exported in `!NIMPHI`, separately from `!NPHI`.
- The GAFF reader applies the permutation [3,2,1,4] to both connectivity and parameter rows. Export applies its inverse (the same permutation) so the internal geometry sequence matches Amber.
- Parameter lookup uses the equivalence of internal type sequences (a,b,c,d) and (a,c,b,d), as in flag1/flag2 of the reader. Geometry is never permuted to canonicalize a parameter. Different parameter lists sharing the same lookup key are rejected.
- Improper 1–4 scaling fields are not checked as proper terms: impropers do not define scaled 1–4 pairs. The existing proper scaling check is unchanged.
- Scope is deliberately limited to nonnegative finite force constants, positive integral periodicities, phases within 0.001 degrees of an integer multiple of 180 degrees, and at most five terms per improper. Exact source phases are retained. Separate harmonic improper objects and other unsupported interactions remain rejected.

## Installation and tests

From the Dynemol-Agent root, back up tools/dynemol_ff.py and extract the ZIP. Run:

    OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p test_improper_export.py -v

All 12 tests should pass in the user's environment with ParmEd installed. The offline environment passed 11 and skipped the real-ParmEd integration test (dependency unavailable). The other tests use a minimal test double populated from the actual uploaded raw CLB Amber records; no production fallback parser is introduced.

Optional isolated force test, requires NumPy and gfortran:

    python3 tests/validate_improper_forces.py /path/to/Dynemol/f_dihed.f

The harness compiles the original file unchanged with minimal interface stubs in a temporary directory. It tests the isolated improper sum in kcal/mol and Angstrom, with PBC disabled and coefficients directly passed in these units. It does not compile or exercise the full production reader, the full MD pipeline or AMBER executables. The parameter assignment and permutations are checked by reproducing the reader's exact-match logic separately. Exact planar singular configurations are not specifically validated; the existing f_dihed.f clamps sin(phi). This test does not establish force equivalence for arbitrary phases or all improper-bearing molecules.

## Recorded results

- Actual raw CLB topology: 24 proper and 6 improper records. Each improper has K=1.1 kcal/mol, n=2 and phase 3.141594 rad (180.0000771 degrees).
- Converter test-double export: 24 proper PSF entries, 6 improper entries, 2 matching improper parameter rows, one assigned term per improper.
- Raw Amber exclusions agree exactly with the bond-graph-derived exclusions; 21 scaled 1–4 pairs and 15 ordinary nonbonded pairs. This is a topology comparison, not a compiled execution of IdentifyNonBonded.f.
- Original and revised converter output is byte-identical for the test-double CLB fixture with improper records removed.
- Isolated force harness: 61 geometries (original plus 60 random distortions, Gaussian displacement standard deviations 0.03, 0.1 and 0.25 Angstrom). Maximum absolute energy difference 2.13895213e-9 kcal/mol; maximum Cartesian force difference 1.88722534e-7 kcal/(mol Angstrom); maximum net force norm 4.41568911e-15 kcal/(mol Angstrom).
- Real ParmEd load/export, complete installed Dynemol execution, and other improper-containing molecular systems remain to be tested. Do not start Stage B if the local integration test or Stage A fails.

## Retry Test 41

Preserve the failed preparation by renaming its directory, then repeat the original prepare command with the same molecule, density and target conditions. No changes to the simulation controller or convergence thresholds are needed.
