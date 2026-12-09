# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Chemical species for the Chapman mechanism.

Short-lived species need not be tracked in the host model, so only long-lived
species inherit from QUACS variable base classes.
"""

import musica.mechanism_configuration as mc
from variables import air_density

from quacs import PerCell, VariableSpec
from quacs.micm import host_species

host_variables: dict[str, VariableSpec] = {}


def tracked(variable: VariableSpec) -> mc.Species:
    host_variables[variable.name] = variable
    return host_species(variable)


# Short-lived species (not tracked across time-steps)

O = mc.Species(name="atomic_oxygen")


# Long-lived species (registered as per-cell variables with host model)


class oxygen(PerCell[float], mc.Species):
    """Molecular oxygen mixing ratio"""

    units = "mol mol-1"
    molecular_weight_kg_mol = 0.0319988  # kg mol-1


O2 = tracked(oxygen.own())


class ozone(PerCell[float], mc.Species):
    """Ozone mixing ratio"""

    units = "mol mol-1"
    molecular_weight_kg_mol = 0.0479982  # kg mol-1


O3 = tracked(ozone.own())


# air density as third-body species concentration

M = tracked(air_density.read_only())


# Phase definitions

gas = mc.Phase(name="gas", species=[O, O2, O3, M])
