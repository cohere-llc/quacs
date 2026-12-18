# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Variables used by the Chapman parameterization set.

Each variable is defined once, here, as a class. The parameterizations and the QUACS
configuration request the variables they use from this module.

The photolysis rate constants are hook-scoped, which means the host never sees them.
They only persist during the run of a hook where a parameterization that sets them runs.
"""

from __future__ import annotations

from quacs import PerCell, PerColumn, PerDomain


class temperature(PerCell[float]):
    """Air temperature"""

    units = "K"


class pressure(PerCell[float]):
    """Air pressure"""

    units = "Pa"


class air_density(PerCell[float]):
    """Amount of air per volume"""

    units = "mol m-3"


class oxygen_photolysis_rate(PerCell[float]):
    """Rate constant of photolysis of molecular oxygen"""

    units = "s-1"
    hook_scoped = True


class ozone_photolysis_rate(PerCell[float]):
    """Rate constant of photolysis of ozone"""

    units = "s-1"
    hook_scoped = True


class cos_solar_zenith_angle(PerColumn[float]):
    """Cosine of the solar zenith angle"""

    units = "1"


class time_step(PerDomain[float]):
    """Model time step"""

    units = "s"
