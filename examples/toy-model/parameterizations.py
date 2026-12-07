# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Three toy parameterizations.

Note that these parameterizations make no assumptions about how the host state is organized.
"""

from __future__ import annotations

import math
from typing import Annotated

import variables

from quacs import QuacsState, attach_variables
from quacs.accessors import Above, Below, Column, Lower, Upper


@attach_variables(
    [
        variables.temperature.update(),
        variables.cos_solar_zenith_angle.read_only(),
        variables.column_heating.own(),
        variables.is_daytime.own(),
        variables.time_step.read_only(),
    ]
)
class HeatingScheme:
    """Raises `temperature` in every grid cell, in proportion to the sunlight on its column,
    and records the net heating of each column."""

    name = "heating"

    def __init__(self, heating_rate: float = 3.0) -> None:
        """`heating_rate` is the temperature increase under an overhead sun, in K per hour."""
        self._heating_rate = heating_rate

    def run(self, state: QuacsState) -> None:
        def heat(
            temperature: variables.temperature,
            cos_solar_zenith_angle: variables.cos_solar_zenith_angle,
            time_step: Annotated[float, variables.time_step],
            heating_rate: float,
        ) -> None:
            heating = heating_rate * time_step / 3600.0 * cos_solar_zenith_angle.get()
            temperature.set(temperature.get() + heating)

        def total_column_heating(
            column: Column,
            cos_solar_zenith_angle: variables.cos_solar_zenith_angle,
            column_heating: variables.column_heating,
            is_daytime: variables.is_daytime,
            time_step: Annotated[float, variables.time_step],
            heating_rate: float,
        ) -> None:
            net_heating = 0.0
            while True:
                net_heating += heating_rate * time_step / 3600.0 * cos_solar_zenith_angle.get()
                if column.at_model_top():
                    break
                column.step_toward_model_top()
            column_heating.set(net_heating)
            is_daytime.set(cos_solar_zenith_angle.get() > 0.0)

        state.for_each_cell(heat, heating_rate=self._heating_rate)
        state.for_each_column(
            total_column_heating,
            heating_rate=self._heating_rate,
            start="surface",
        )


@attach_variables(
    [
        variables.ozone.own(),
        variables.actinic_flux.own(),
        variables.absorbed_flux.own(),
        variables.temperature.read_only(),
        variables.chemistry_updates.own(),
        variables.is_daytime.read_only(),
    ]
)
class OzoneChemistry:
    """Produces and removes `ozone` in every grid cell.

    Production is driven by an actinic flux that is attenuated by the ozone in each cell
    it passes through. The flux is calculated at the interfaces between cells, working
    down each column from the model top.
    """

    name = "ozone_chemistry"

    def __init__(
        self,
        production_rate: float = 0.02,
        loss_fraction: float = 0.05,
        attenuation: float = 0.5,
    ) -> None:
        self._production_rate = production_rate
        self._loss_fraction = loss_fraction
        self._attenuation = attenuation

    def run(self, state: QuacsState) -> None:
        production_rate = self._production_rate
        loss_fraction = self._loss_fraction
        attenuation = self._attenuation

        def attenuate(
            column: Column,
            ozone: variables.ozone,
            is_daytime: variables.is_daytime,
            upper_flux: Upper[variables.actinic_flux],
            lower_flux: Lower[variables.actinic_flux],
        ) -> None:
            upper_flux.set(1.0 if is_daytime.get() else 0.0)
            while True:
                lower_flux.set(upper_flux.get() * math.exp(-attenuation * ozone.get()))
                if column.at_surface():
                    break
                column.step_toward_surface()

        def react(
            ozone: variables.ozone,
            temperature: variables.temperature,
            absorbed_flux: variables.absorbed_flux,
            chemistry_updates: variables.chemistry_updates,
            upper_flux: Upper[variables.actinic_flux],
            lower_flux: Lower[variables.actinic_flux],
        ) -> None:
            current = ozone.get()
            production = production_rate * lower_flux.get() * temperature.get() / 290.0
            ozone.set((current + production) * (1.0 - loss_fraction))
            absorbed_flux.set(upper_flux.get() - lower_flux.get())
            chemistry_updates.set(chemistry_updates.get() + 1)

        state.for_each_column(attenuate, start="model_top")
        state.for_each_cell(react)


@attach_variables(
    [
        variables.ozone_flux.own(),
        variables.surface_ozone_flux.own(),
        variables.model_top_ozone_flux.own(),
        variables.ozone.read_only(),
        variables.surface_wind_speed.read_only(),
    ]
)
class SurfaceDeposition:
    """Calculates the downward flux of ozone through every interface: mixing between grid
    cells, and deposition at the surface."""

    name = "surface_deposition"

    def __init__(self, deposition_velocity: float = 0.01, mixing_rate: float = 0.1) -> None:
        self._deposition_velocity = deposition_velocity
        self._mixing_rate = mixing_rate

    def run(self, state: QuacsState) -> None:
        deposition_velocity = self._deposition_velocity
        mixing_rate = self._mixing_rate

        def calculate_flux(
            ozone_flux: variables.ozone_flux,
            ozone_above: Above[variables.ozone],
            ozone_below: Below[variables.ozone],
            wind_speed: variables.surface_wind_speed,
        ) -> None:
            if ozone_above is None:
                # Nothing enters through the model top.
                ozone_flux.set(0.0)
            elif ozone_below is None:
                # Deposition at the surface.
                ozone_flux.set(
                    deposition_velocity * (1.0 + 0.1 * wind_speed.get()) * ozone_above.get()
                )
            else:
                ozone_flux.set(mixing_rate * (ozone_above.get() - ozone_below.get()))

        def record_boundaries(
            column: Column,
            upper_flux: Upper[variables.ozone_flux],
            lower_flux: Lower[variables.ozone_flux],
            surface_flux: variables.surface_ozone_flux,
            model_top_flux: variables.model_top_ozone_flux,
        ) -> None:
            column.select_model_top()
            model_top_flux.set(upper_flux.get())
            column.select_surface_cell()
            surface_flux.set(lower_flux.get())

        state.for_each_interface(calculate_flux)
        state.for_each_column(record_boundaries)
