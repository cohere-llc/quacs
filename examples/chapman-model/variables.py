# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Variables used by the Chapman parameterization set.

Each variable is defined once, here, as a class. The parameterizations and the QUACS
configuration request the variables they use from this module.

The photolysis rate constants are hook-scoped, which means the host never sees them.
They only persist during the run of a hook where a parameterization that sets them runs.
"""

from __future__ import annotations

from musica.mechanism_configuration import Species

from quacs import PerCell, PerColumn, PerDomain


class temperature(PerCell[float]):
    """Air temperature"""

    units = "K"


class pressure(PerCell[float]):
    """Air pressure"""

    units = "Pa"


class air_density(PerCell[float], Species):
    """Amount of air per volume

    The third-body species "M" is an alias for air density,
    so we inherit from a MICM species and set relevant properties
    """

    units = "mol m-3"
    is_third_body = True


class oxygen_photolysis_rate(PerCell[float]):
    """Rate constant of photolysis of molecular oxygen"""

    name = "PHOTO.O2"
    units = "s-1"
    is_rate_constant = True
    hook_scoped = True


class ozone_photolysis_rate(PerCell[float]):
    """Rate constant of photolysis of ozone"""

    name = "PHOTO.O3"
    units = "s-1"
    is_rate_constant = True
    hook_scoped = True


class cos_solar_zenith_angle(PerColumn[float]):
    """Cosine of the solar zenith angle"""

    units = "1"


class time_step(PerDomain[float]):
    """Model time step"""

    units = "s"
