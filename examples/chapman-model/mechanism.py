# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The QUACS configuration of the Chapman model.

The chemistry is the Chapman mechanism, which forms ozone from oxygen in sunlight:

    O2 + light -> O + O
    O + O2 + M -> O3 + M
    O3 + light -> O + O2
    O + O3     -> O2 + O2

The mechanism is defined here with MICM's Python API using QUACS variable definitions
to populate the tracked species and externally calculated rate parameters.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import musica.mechanism_configuration as mc
import species
import variables
from species import *

from quacs.micm import MicmChemistry

# MICM works in mol m-3. Rate constants are usually published in molecule cm-3.
PER_MOLE = 6.02214076e23 * 1.0e-6  # cm3 molecule-1 to m3 mol-1


mechanism = mc.Mechanism(
    name="Chapman",
    species=[O, O2, O3, M],
    phases=[gas],
    reactions=[
        mc.Photolysis(name="O2", reactants=[O2], products=[(O, 2)], gas_phase=gas),
        mc.Arrhenius(
            name="O+O2",
            A=6.0e-34 * PER_MOLE**2,
            B=-2.4,
            reactants=[O, O2, M],
            products=[O3, M],
            gas_phase=gas,
        ),
        mc.Photolysis(name="O3", reactants=[O3], products=[O, O2], gas_phase=gas),
        mc.Arrhenius(
            name="O+O3",
            A=8.0e-12 * PER_MOLE,
            C=-2060.0,
            reactants=[O, O3],
            products=[(O2, 2)],
            gas_phase=gas,
        ),
    ],
)


def is_micm_species(obj: Any) -> bool:
    return isinstance(obj, mc.Species)


class Chapman(MicmChemistry):
    """A MICM parameterization for Chapman chemistry."""

    def __init__(self, name: str, conversion: Callable) -> None:
        super().__init__(
            mechanism,
            species={
                s.name: species.host_variables.get(s.name)
                for _, s in inspect.getmembers(species, is_micm_species)
                if not s.is_third_body  # exclude parameterized species
            },
            rate_parameters={
                rc.name: rc
                for _, rc in inspect.getmembers(variables, inspect.isclass)
                if rc.__module__ == variables.__name__
                and hasattr(rc, "is_rate_constant")
                and rc.is_rate_constant
            },
            temperature=variables.temperature,
            pressure=variables.pressure,
            air_density=variables.air_density,
            time_step=variables.time_step,
            conversion=conversion,
            name=name,
        )
