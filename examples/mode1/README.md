# Mode 1: pure liquids from SMILES

Mode 1 needs RDKit, AmberTools (antechamber, parmchk2, tleap), ParmEd and Packmol. The force field
is GAFF2 with AM1-BCC charges; the starting geometry comes from the SMILES.

Chlorobenzene, 100 molecules:

```bash
dynemol-agent run-all --smiles 'Clc1ccccc1' --residue CLB --formula C6H5Cl \
    --count 100 --density 1.098 --output runs/clb 2>&1 | tee runs/clb.log
```

DMSO needs a validated torsion override (LEaP assigns an asymmetric torsion otherwise); the
agent names the file in its message if it is missing:

```bash
dynemol-agent run-all --smiles 'CS(C)=O' --residue DMS --formula C2H6OS \
    --count 100 --density 1.0955 --frcmod overrides/DMS.frcmod --output runs/dms
```

Observed: chlorobenzene, cyclohexane and DMSO passed screening at the end of the 20 ps pilot
(38.5–40.5 ps of MD in total).
