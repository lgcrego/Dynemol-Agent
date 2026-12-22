
"""Test kinetic temperature reconstruction."""

from pathlib import Path
import numpy as np

from dynemol_agent.analysis import read_series, NUCLEAR

from dynemol_agent.thermal import (
    read_thermal_metadata,
    calculate_kinetic_temperatures,
    KB_EV
)


def check_system(workdir, dt_fs, expected_type):

    workdir = Path(workdir)

    metadata = read_thermal_metadata(workdir)

    assert metadata is not None
    assert metadata.thermostat_type == expected_type

    data = read_series(
        workdir / "ancillary.trunk/nuclear_dyn.dat",
        NUCLEAR,
        dt_fs
    )

    result = calculate_kinetic_temperatures(
        data["temperature_K"],
        data["kinetic_eV"],
        metadata,
        kinetic_energy_active_only=True
    )

    print("\n" + "=" * 60)
    print(f"System: {workdir}")
    print(f"Thermostat: {metadata.thermostat_type}")
    print(f"Temperature DOF: {metadata.temperature_dof}")
    print(f"Atomic DOF: {metadata.atomic_dof}")
    print(f"Internal DOF: {metadata.internal_dof}")

    print("\nTemperature analysis:")

    for key, values in result.items():

        if key.endswith("_K"):

            print(
                f"{key:30s}"
                f" mean = {np.mean(values):12.5f}"
                f" final = {values[-1]:12.5f}"
            )

    if metadata.thermostat_type == "atomic":

        difference = result["temperature_difference_K"]
        max_error = np.max(np.abs(difference))

        print(f"\nMaximum temperature difference: {max_error:.6f} K")

        # Provisional diagnostic tolerance.
        assert max_error < 0.1, (
            "Atomic temperature and kinetic energy disagree"
        )

    else:

        reconstructed = (
            result["kinetic_com_eV"]
            + result["kinetic_internal_eV"]
        )

        assert np.allclose(
            reconstructed,
            data["kinetic_eV"],
            rtol=0.0,
            atol=1.0e-5
        )

    print("PASS")


def main():

    check_system(
        "simulations/test24/stage_01",
        dt_fs=0.01,
        expected_type="molecular"
    )

    check_system(
        "simulations/test25/stage_01",
        dt_fs=0.1,
        expected_type="atomic"
    )


if __name__ == "__main__":
    main()

