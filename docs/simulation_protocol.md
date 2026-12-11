## Force-field numerical validation

When comparing Dynemol with Amber for isolated
molecular systems:

- Disable periodic boundary conditions.
- Use identical atomic coordinates.
- Set damping_Wolf = 0.
- Use a sufficiently large cutoff radius (e.g. 100 Å).

Dynemol's cutoff-dependent corrections affect
intermolecular LJ and Coulomb energies.

A large cutoff radius eliminates the observed LJ
discrepancy with Amber in the two-ACN test.

These settings are intended for numerical validation,
not for condensed-phase molecular dynamics.
