
"""Thermal metadata and kinetic temperature analysis for Dynemol."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Boltzmann constant in eV/K, consistent with Dynemol.
KB_EV = 1.3806488e-23 / 1.6021766339e-19


@dataclass(frozen=True)
class ThermalMetadata:

    thermostat_algorithm: str
    thermostat_type: str
    temperature_dof: int
    atomic_dof: int
    active_atoms: int
    active_molecules: int
    # Thermal groups of a molecular thermostat (Dynemol writes them since the DWFF mixtures):
    # one per ordinary molecule plus one per atom of a DWFF molecule. None for older runs,
    # where the groups are the molecules.
    thermal_groups: int | None = None
    dwff_atom_groups: int = 0
    # Degrees of freedom held by conserved momenta (total linear momentum, and angular
    # momentum where periodicity allows it); Dynemol excludes them from the temperature.
    # 0 for runs from Dynemol versions that do not report it.
    conserved_dof: int = 0

    @property
    def groups(self):
        return thermal_groups(self)

    @property
    def thermostat_dof(self):
        """Degrees of freedom of the reported temperature."""
        return self.temperature_dof - self.conserved_dof

    @property
    def internal_dof(self):

        if self.thermostat_type == "molecular":
            return self.atomic_dof - self.temperature_dof

        return None


def read_thermal_metadata(workdir):
    """Read the effective thermal description reported by Dynemol.

    Return None for older simulations without thermal metadata.
    """

    path = Path(workdir) / "log.trunk/thermal_metadata.dat"

    if not path.exists():
        return None

    data = {}

    for line in path.read_text().splitlines():

        line = line.split("!", 1)[0].strip()

        if not line:
            continue

        if "=" not in line:
            raise ValueError(f"Invalid metadata line: {line}")

        key, value = map(str.strip, line.split("=", 1))
        key = key.lower()

        if key in data:
            raise ValueError(f"Duplicate metadata key: {key}")

        data[key] = value

    required = (
        "thermostat_algorithm",
        "thermostat_type",
        "temperature_dof",
        "atomic_dof",
        "active_atoms",
        "active_molecules"
    )

    missing = [key for key in required if key not in data]

    if missing:
        raise ValueError(f"Missing thermal metadata: {missing}")

    metadata = ThermalMetadata(
        thermostat_algorithm=data["thermostat_algorithm"],
        thermostat_type=data["thermostat_type"].lower(),
        temperature_dof=int(data["temperature_dof"]),
        atomic_dof=int(data["atomic_dof"]),
        active_atoms=int(data["active_atoms"]),
        active_molecules=int(data["active_molecules"]),
        thermal_groups=int(data["thermal_groups"]) if "thermal_groups" in data else None,
        dwff_atom_groups=int(data.get("dwff_atom_groups", 0)),
        conserved_dof=int(data.get("conserved_dof", 0))
    )

    if metadata.thermostat_type not in ("atomic", "molecular"):
        raise ValueError("Unknown thermostat type")

    if metadata.active_atoms <= 0:
        raise ValueError("Invalid number of active atoms")

    if metadata.active_molecules < 0:
        raise ValueError("Invalid number of active molecules")

    if metadata.atomic_dof <= 0:
        raise ValueError("Invalid atomic degrees of freedom")

    if not 0 < metadata.temperature_dof <= metadata.atomic_dof:
        raise ValueError("Invalid temperature degrees of freedom")

    if not 0 <= metadata.conserved_dof < metadata.temperature_dof:
        raise ValueError("Invalid conserved degrees of freedom")

    if metadata.thermostat_type == "atomic":

        if metadata.temperature_dof != metadata.atomic_dof:
            raise ValueError("Inconsistent atomic degrees of freedom")

    return metadata


def thermal_groups(metadata):
    """Number of thermal groups of a molecular thermostat (metadata object or dict)."""
    get = metadata.get if isinstance(metadata, dict) else lambda k, d=None: getattr(metadata, k, d)
    groups = get("thermal_groups")
    return int(groups) if groups is not None else int(get("active_molecules"))


def calculate_kinetic_temperatures(
    temperature,
    kinetic_energy,
    metadata,
    *,
    kinetic_energy_active_only=False
):
    """Calculate kinetic temperatures from Dynemol output.

    Parameters
    ----------
    temperature : array_like
        Reported thermostat temperature in K.

    kinetic_energy : array_like
        Total atomic kinetic energy of the simulation cell in eV.

    metadata : ThermalMetadata
        Effective thermal description.

    kinetic_energy_active_only : bool
        Confirm that the kinetic energy contains only contributions
        from active degrees of freedom.

    Returns
    -------
    dict
        NumPy arrays containing the relevant kinetic temperatures.
    """

    if metadata is None:
        raise ValueError("Thermal metadata unavailable")

    if not kinetic_energy_active_only:
        raise ValueError(
            "Active-degree-of-freedom kinetic energy must be confirmed"
        )

    T = np.asarray(temperature, dtype=float)
    E = np.asarray(kinetic_energy, dtype=float)

    if T.shape != E.shape or T.size == 0:
        raise ValueError("Incompatible temperature and energy arrays")

    if not np.isfinite(T).all() or not np.isfinite(E).all():
        raise ValueError("Nonfinite thermal data")

    if np.any(T < 0) or np.any(E < 0):
        raise ValueError("Negative temperature or kinetic energy")

    # The conserved momenta belong to the motion of the whole system's centre of
    # mass: they leave both the thermostatted and the total atomic counts.
    f_conserved = metadata.conserved_dof
    f_atomic = metadata.atomic_dof - f_conserved
    f_temperature = metadata.temperature_dof - f_conserved

    T_atomic = 2.0 * E / (f_atomic * KB_EV)

    result = {
        "temperature_reported_K": T,
        "temperature_atomic_K": T_atomic
    }

    if metadata.thermostat_type == "atomic":

        result["temperature_difference_K"] = T_atomic - T

    elif metadata.thermostat_type == "molecular":

        E_com = 0.5 * f_temperature * KB_EV * T
        E_internal = E - E_com

        # Allow for the five-decimal output precision in Dynemol.
        tolerance_eV = (
            5.1e-6
            + 0.5 * f_temperature * KB_EV * 5.1e-6
        )

        if np.any(E_internal < -tolerance_eV):
            raise ValueError(
                "Molecular kinetic energy exceeds total kinetic energy"
            )

        E_internal = np.maximum(E_internal, 0.0)

        result.update({
            "temperature_com_K": T,
            "kinetic_com_eV": E_com,
            "kinetic_internal_eV": E_internal
        })

        f_internal = metadata.internal_dof

        if f_internal > 0:

            result["temperature_internal_K"] = (
                2.0 * E_internal / (f_internal * KB_EV)
            )

        elif np.any(E_internal > tolerance_eV):
            raise ValueError(
                "Internal kinetic energy without internal degrees of freedom"
            )

    else:
        raise ValueError("Unknown thermostat type")

    return result

