# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The QUACS configuration of the Chapman model."""

from __future__ import annotations

import inspect
from typing import Any

import species
import variables as var
from mechanism import mechanism
from musica.mechanism_configuration import Species
from parameterizations import Air, InitialComposition, Photolysis

from quacs.micm import MicmChemistry, molar_mixing_ratios


def is_micm_species(obj: Any) -> bool:
    return isinstance(obj, Species)


chemistry = MicmChemistry(
    mechanism,
    species={
        "O": None,
        "oxygen": species.oxygen.own(),
        "ozone": species.ozone.own(),
        "air_density": var.air_density.read_only(),
    },
    rate_parameters={
        rc.name: rc
        for _, rc in inspect.getmembers(var, inspect.isclass)
        if rc.__module__ == var.__name__ and hasattr(rc, "is_rate_constant") and rc.is_rate_constant
    },
    temperature=var.temperature,
    pressure=var.pressure,
    air_density=var.air_density,
    time_step=var.time_step,
    conversion=molar_mixing_ratios(var.air_density),
)

hooks = {
    "initial_conditions": [InitialComposition()],
    "chemistry": [Air(), Photolysis(), chemistry],
}
