# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Variables used by the toy parameterization set.

Each variable is defined once, here, as a class. The class says where the variable has
values (`PerCell`, `PerInterface`, ...) and the type of its values. Its documentation is
its description. The toy parameterizations request the variables they use from this
module, and use the classes as the types of their functions' arguments.

Mapping to host application variable names is set in the QUACS configuration file, when
needed.
"""

from __future__ import annotations

from quacs import PerCell, PerColumn, PerDomain, PerInterface, PerModelTopCell, PerSurfaceCell


class temperature(PerCell[float]):
    """Air temperature"""

    units = "K"


class ozone(PerCell[float]):
    """Ozone mixing ratio"""

    units = "mol mol-1"


class absorbed_flux(PerCell[float]):
    """Actinic flux absorbed in the grid cell"""

    units = "1"


class chemistry_updates(PerCell[int]):
    """Number of times the chemistry has updated the grid cell"""

    units = "1"


class actinic_flux(PerInterface[float]):
    """Actinic flux relative to the flux at the model top"""

    units = "1"


class ozone_flux(PerInterface[float]):
    """Downward ozone flux"""

    units = "mol m-2 s-1"


class cos_solar_zenith_angle(PerColumn[float]):
    """Cosine of the solar zenith angle"""

    units = "1"


class column_heating(PerColumn[float]):
    """Temperature increase summed over the grid cells of the column"""

    units = "K"


class is_daytime(PerColumn[bool]):
    """Whether the sun is above the horizon"""

    units = "1"


class surface_wind_speed(PerSurfaceCell[float]):
    """10 m wind speed"""

    units = "m s-1"


class surface_ozone_flux(PerSurfaceCell[float]):
    """Downward ozone deposition flux at the surface"""

    units = "mol m-2 s-1"


class model_top_ozone_flux(PerModelTopCell[float]):
    """Downward ozone flux at the model top"""

    units = "mol m-2 s-1"


class time_step(PerDomain[float]):
    """Model time step"""

    units = "s"
