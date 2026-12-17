# Examples

Each folder holds the inputs of a system thermalized with Dynemol-Agent during development
(the test numbers refer to the development log in `docs/development_history.md`). Run the
commands from the repository root (after `mkdir -p runs`), once `dynemol-agent check-env` reports no missing item
and `DYNEMOL_AGENT_LAUNCHER` points at your launcher (template: `launcher/run-dynemol.sh`).

| folder | system | mode | tested in |
|---|---|---|---|
| [`mode1/`](mode1/README.md) | pure liquids from SMILES (chlorobenzene, DMSO) | 1 | tests 44–46 |
| [`water_acetonitrile/`](water_acetonitrile/README.md) | 200 flexible TIP3P water + 200 acetonitrile | 2 | test54 |
| [`dwff_water_acetonitrile/`](dwff_water_acetonitrile/README.md) | 200 dissociative (DWFF) water + 200 acetonitrile | 2 | test55 |
| [`heptazine_in_water/`](heptazine_in_water/README.md) | one heptazine at the centre of 400 flexible TIP3P water | 2 | tests 49, 51 |
| [`launcher/`](launcher/run-dynemol.sh) | template launcher script | — | — |

A full run takes hours on a workstation (test54: about 3 h; test55: about 2 h).
`--stop-after prepare` checks the inputs in seconds.
