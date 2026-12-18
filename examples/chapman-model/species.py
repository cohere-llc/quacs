# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Chemical species for the Chapman mechanism.

Each species is defined for MICM with musica. The long-lived species are also defined
as QUACS variables, with the same names, so that the model holds them. Short-lived
species need not be held by the model.
"""

import musica.mechanism_configuration as mc
import variables

from quacs import PerCell

# Long-lived species (the model holds them between time steps)


class oxygen(PerCell[float]):
    """Molecular oxygen concentration"""

    units = "mol m-3"


class ozone(PerCell[float]):
    """Ozone concentration"""

    units = "mol m-3"


O2 = mc.Species(name=oxygen.name, molecular_weight_kg_mol=0.0319988)
O3 = mc.Species(name=ozone.name, molecular_weight_kg_mol=0.0479982)

# Short-lived species (not kept between time steps)

O = mc.Species(name="atomic_oxygen")

# The third body of a reaction, whose concentration MICM takes from the air density

M = mc.Species(name=variables.air_density.name, is_third_body=True)

# Phase definitions

gas = mc.Phase(name="gas", species=[O, O2, O3, M])
