# Dissociative (DWFF) water + acetonitrile

200 water molecules with Dynemol's dissociative water model (residue `HOH`, types `OX`/`HX`,
`use_DWFF_type = SPC_LIKE`) and 200 six-site acetonitrile (Nikitin & Lyubartsev 2007). The water
atoms are thermal groups of their own while each acetonitrile is one group; this needs a Dynemol
build with the thermal-group changes (`SingleNode`, December 2026 or later).

Files: `input.prm` (DWFF special pairs and acetonitrile), `HOH.psf` (no bonds: the model's charges
replace the PSF charges), `HOH.pdb` (one water; a bondless PSF cannot be turned into a geometry),
`ACN.psf` (acetonitrile is built from it).

```bash
dynemol-agent run-all --dynemol-ff examples/dwff_water_acetonitrile \
    --component HOH examples/dwff_water_acetonitrile/HOH.pdb 200 --component ACN 200 \
    --dwff-type spc_like --density 0.845 --cutoff 10.5 --damping-wolf 0.3 \
    --output runs/dwff_acn 2>&1 | tee runs/dwff_acn.log
```

Test55: passed at the first attempt (47 ps of MD), pressure about 0.8 atm, density 0.846 g/cm³.
`utils/proton_transfer_check.py` found one transient proton transfer in 30 ps.
