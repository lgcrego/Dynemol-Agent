# Heptazine in water

One heptazine (GAFF types, residue `HTZ`) fixed at the box centre in 400 flexible TIP3P water.

Files: `input.prm`, `HTZ.psf`, `HTZ.pdb` (one molecule, GAFF types and element symbols),
`WAT.psf` (water is built from it).

```bash
dynemol-agent run-all --dynemol-ff examples/heptazine_in_water \
    --component HTZ examples/heptazine_in_water/HTZ.pdb 1 --component WAT 400 --center HTZ \
    --density 0.997 --cutoff 10.5 --damping-wolf 0.3 --output runs/htz_water 2>&1 | tee runs/htz_water.log
```

Tests 49 and 51: thermalized at 20 ps and passed the production check; density 1.072 g/cm³
(flexible TIP3P with these electrostatics settings is denser than real water: 1.059 g/cm³ for
pure water in test50).
