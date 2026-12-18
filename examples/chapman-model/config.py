# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The QUACS configuration of the Chapman model."""

from __future__ import annotations

import species
import variables as var
from chemistry import ChapmanChemistry
from parameterizations import Air, InitialComposition, Photolysis

from quacs import Mapped, PerCell, define
from quacs.variables import Definition

air = Air()

hooks = {
    "initial_conditions": [air, InitialComposition()],
    "chemistry": [air, Photolysis(), ChapmanChemistry()],
}


def concentration(mixing_ratio: float, air_density: float) -> float:
    return mixing_ratio * air_density


def mixing_ratio(concentration: float, mixing_ratio: float, air_density: float) -> float:
    return concentration / air_density


def as_mixing_ratio(definition: Definition) -> Mapped:
    """Says that the model holds a species as a molar mixing ratio, under the same name.

    The parameterizations use concentrations [mol m-3]. The value is converted each time
    a parameterization reads or sets the species.
    """
    held = define(
        definition.name,
        PerCell[float],
        units="mol mol-1",
        description=f"Molar mixing ratio of {definition.name}",
    )
    return Mapped(concentration, [held, var.air_density], write=mixing_ratio, to=held)


mapping = {
    definition: as_mixing_ratio(definition) for definition in (species.oxygen, species.ozone)
}
