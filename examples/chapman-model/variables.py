# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Variables used by the Chapman parameterization set.

Each variable is defined once, here. The parameterizations and the QUACS configuration
request the variables they use from this module.
"""

from __future__ import annotations

from quacs import VariableDefinition
from quacs.shapes import GridShape

temperature = VariableDefinition(
    "temperature",
    GridShape.CELL,
    "float",
    "K",
    "Air temperature",
)
pressure = VariableDefinition(
    "pressure",
    GridShape.CELL,
    "float",
    "Pa",
    "Air pressure",
)
air_density = VariableDefinition(
    "air_density",
    GridShape.CELL,
    "float",
    "mol m-3",
    "Amount of air per volume",
)
atomic_oxygen = VariableDefinition(
    "atomic_oxygen",
    GridShape.CELL,
    "float",
    "mol mol-1",
    "Atomic oxygen mixing ratio",
)
oxygen = VariableDefinition(
    "oxygen",
    GridShape.CELL,
    "float",
    "mol mol-1",
    "Molecular oxygen mixing ratio",
)
ozone = VariableDefinition(
    "ozone",
    GridShape.CELL,
    "float",
    "mol mol-1",
    "Ozone mixing ratio",
)
oxygen_photolysis_rate = VariableDefinition(
    "oxygen_photolysis_rate",
    GridShape.CELL,
    "float",
    "s-1",
    "Rate of photolysis of molecular oxygen",
)
ozone_photolysis_rate = VariableDefinition(
    "ozone_photolysis_rate",
    GridShape.CELL,
    "float",
    "s-1",
    "Rate of photolysis of ozone",
)
cos_solar_zenith_angle = VariableDefinition(
    "cos_solar_zenith_angle",
    GridShape.COLUMN,
    "float",
    "1",
    "Cosine of the solar zenith angle",
)
time_step = VariableDefinition(
    "time_step",
    GridShape.DOMAIN,
    "float",
    "s",
    "Model time step",
)
