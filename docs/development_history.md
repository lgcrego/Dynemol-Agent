# Development history

Dynemol-Agent was developed in 2026 against the Dynemol `SingleNode` branch, with each
change tested on real runs. The examples and several defaults refer to these tests.

| tests | system | what was learned or added |
|---|---|---|
| 41 | chlorobenzene (100) | periodic GAFF2 improper export ([note](improper_export.md)); four-stage relaxation |
| 42–43 | chlorobenzene | atom-scaling barostat in molecular mode heats internal modes; rigid centre-of-mass scaling in `barostat.f`; stage_04 shortened to 5 ps |
| 44–46 | chlorobenzene, cyclohexane, DMSO | passed screening at the end of the 20 ps pilot; DMSO needs `overrides/DMS.frcmod` |
| 48–51 | heptazine + 400 flexible TIP3P water (Mode 2) | Mode 2 with Dynemol-ready force fields; `--cutoff` / `--damping-wolf`; internal temperature judged by its mean (slow swings in flexible water); production check at 0.2 fs; production-check figure |
| 50 | 400 flexible TIP3P water | density 1.059 g/cm³ with cutoff 10.5 Å / damping 0.3 (water models come out dense with these settings) |
| 52–53 | 400 DWFF water (diffuse, spc_like) | atomic thermostat in the rolling window; resume after interruption; transient proton transfer |
| 54 | 200 TIP3P water + 200 acetonitrile | molecules built from their PSF; `production-check --extend`; internal temperature of the check judged over 30 ps |
| 55 | 200 DWFF water + 200 acetonitrile | thermal groups in Dynemol and the agent (DWFF atoms as groups of their own) |
| 56 | toluene in a tetracationic cage, 267 DWFF water, 400 acetonitrile, 4 I⁻ | `--structure` (complete system PDB); input.prm entries defined twice with different values now stop preparation |

Earlier experimental controllers (Kalman/adaptive thermalization) were removed in the
December 2026 cleanup; they remain at the git tag `pre-cleanup`.
