# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Parameterizations that set conditions needed to solve chemistry.

The Chapman model has a temperature and the angle of the sun, but no pressure, air
density, photolysis rates, or chemical species. These three parameterizations set them.
The chemistry itself is `quacs.micm.MicmChemistry`, which the configuration sets up.
"""

from __future__ import annotations

import species
import variables

from quacs import QuacsState, attach_variables
from quacs.accessors import Column

GAS_CONSTANT = 8.31446261815324  # J mol-1 K-1


@attach_variables(
    [
        variables.pressure.own(),
        variables.air_density.own(),
        variables.temperature.read_only(),
    ]
)
class Air:
    """Sets the pressure and air density of every grid cell.

    The pressure is `surface_pressure` [Pa] in the lowest grid cell, and is multiplied by
    `pressure_ratio` for each grid cell above it.
    """

    name = "air"

    def __init__(self, surface_pressure: float = 5000.0, pressure_ratio: float = 0.5) -> None:
        self._surface_pressure = surface_pressure
        self._pressure_ratio = pressure_ratio

    def run(self, state: QuacsState) -> None:
        surface_pressure = self._surface_pressure
        pressure_ratio = self._pressure_ratio

        def set_air(
            column: Column,
            pressure: variables.pressure,
            air_density: variables.air_density,
            temperature: variables.temperature,
        ) -> None:
            current = surface_pressure
            while True:
                pressure.set(current)
                air_density.set(current / (GAS_CONSTANT * temperature.get()))
                if column.at_model_top():
                    break
                column.step_toward_model_top()
                current *= pressure_ratio

        state.for_each_column(set_air)


@attach_variables(
    [
        variables.oxygen_photolysis_rate.own(),
        variables.ozone_photolysis_rate.own(),
        variables.cos_solar_zenith_angle.read_only(),
    ]
)
class Photolysis:
    """Sets the photolysis rates of every grid cell, in proportion to the sunlight on its
    column.

    `oxygen_rate` and `ozone_rate` are the rates under an overhead sun [s-1].
    """

    name = "photolysis"

    def __init__(self, oxygen_rate: float = 1.0e-10, ozone_rate: float = 5.0e-4) -> None:
        self._oxygen_rate = oxygen_rate
        self._ozone_rate = ozone_rate

    def run(self, state: QuacsState) -> None:
        def set_rates(
            oxygen_photolysis_rate: variables.oxygen_photolysis_rate,
            ozone_photolysis_rate: variables.ozone_photolysis_rate,
            cos_solar_zenith_angle: variables.cos_solar_zenith_angle,
            oxygen_rate: float,
            ozone_rate: float,
        ) -> None:
            sunlight = max(cos_solar_zenith_angle.get(), 0.0)
            oxygen_photolysis_rate.set(oxygen_rate * sunlight)
            ozone_photolysis_rate.set(ozone_rate * sunlight)

        state.for_each_cell(
            set_rates,
            oxygen_rate=self._oxygen_rate,
            ozone_rate=self._ozone_rate,
        )


@attach_variables(
    [species.oxygen.update(), species.ozone.update(), variables.air_density.read_only()]
)
class InitialComposition:
    """Sets the concentrations that the chemistry starts from, in every grid cell.

    `oxygen` and `ozone` are molar mixing ratios [mol mol-1], which are the same in every
    grid cell. The concentrations follow from the air density, so `Air` must run first.

    The chemistry owns the species, so the host application creates them as zero. This
    parameterization runs once, before the first time step.
    """

    name = "initial_composition"

    def __init__(self, oxygen: float = 0.21, ozone: float = 1.0e-6) -> None:
        self._oxygen = oxygen
        self._ozone = ozone

    def run(self, state: QuacsState) -> None:
        def fill(
            oxygen: species.oxygen,
            ozone: species.ozone,
            air_density: variables.air_density,
            initial_oxygen: float,
            initial_ozone: float,
        ) -> None:
            oxygen.set(initial_oxygen * air_density.get())
            ozone.set(initial_ozone * air_density.get())

        state.for_each_cell(fill, initial_oxygen=self._oxygen, initial_ozone=self._ozone)
