# Water + acetonitrile (flexible TIP3P)

200 flexible TIP3P water and 200 acetonitrile (x = 0.5). Acetonitrile is the six-site model of
A. M. Nikitin and A. P. Lyubartsev, *J. Comput. Chem.* **28**, 2020–2026 (2007),
doi:10.1002/jcc.20721; the experimental density at x = 0.5 and 298 K is about 0.845 g/cm³.

Files: `input.prm` (both species), `WAT.psf`, `ACN.psf`. No PDB is needed: both molecules are
built from their PSF (RDKit perceives the C≡N triple bond from the connectivity).

```bash
dynemol-agent run-all --dynemol-ff examples/water_acetonitrile \
    --component WAT 200 --component ACN 200 --density 0.845 \
    --cutoff 10.5 --damping-wolf 0.3 --output runs/water_acn 2>&1 | tee runs/water_acn.log
```

Test54: thermalized at 20 ps; the first production check failed on a slow swing of the internal
temperature (since then judged over 30 ps); after `production-check --extend 20` it passed.
Final density 0.849 g/cm³.
