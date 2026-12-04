# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Conversions between an host applications species amounts and MICM concentrations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numba
from numba.extending import is_jitted

from quacs.variables import VariableDefinition

# Values required to perform a conversion, except the species amounts
type ConversionInput = VariableDefinition | float | Mapping[str, float]


def _compiled(function: Callable[..., float]) -> Callable[..., float]:
    """Compiles a function with Numba, if needed."""
    if is_jitted(function):
        return function
    compiled: Callable[..., float] = numba.njit(function)
    return compiled


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Conversion:
    """Converts a host application's species amounts to/from MICM concentrations.

    `to_micm(amount, *inputs)` returns the concentration [mol m-3] for an amount held
    by the host application. `from_micm(concentration, *inputs)` returns the amount
    in the host application's unit for a MICM concentration. Both must apply plain
    numeric code to plain numbers. They will be compiled with Numba.

    `inputs` are the other values the two functions need, in the order they
    expect them. They can include:

    - a `VariableDefinition`: The variable's value for the grid cell. It must be a
    float, and cannot be a per-interface value.
    - a number: the same value for every species.
    - a `dict` of numbers keyed by MICM species name: a value for each species.

    For example, a host application that uses mass mixing ratios would use:
    ```
    def to_micm(mass_mixing_ratio, air_density, molar_mass):
        return mass_mixing_ratio * air_density / molar_mass

    def from_micm(concentration, air_density, molar_mass):
        return concentration * molar_mass / air_density

    Conversion(to_micm, from_micm, [variables.air_density, {"O3": 0.048, "O2": 0.032}])
    ```
    """

    def __init__(
        self,
        to_micm: Callable[..., float],
        from_micm: Callable[..., float],
        inputs: Sequence[ConversionInput] = (),
    ) -> None:
        for value in inputs:
            if isinstance(value, Mapping):
                valid = all(_is_number(number) for number in value.values())
            else:
                valid = isinstance(value, VariableDefinition) or _is_number(value)
            if not valid:
                raise TypeError(
                    f"A conversion input must be a VariableDefinition, a number, or a dict "
                    f"of numbers by species name, not {value!r}."
                )
        self.to_micm = _compiled(to_micm)
        self.from_micm = _compiled(from_micm)
        self.inputs = tuple(inputs)


def _unchanged(amount: float) -> float:
    return amount


def _multiply(amount: float, factor: float) -> float:
    return amount * factor


def _divide(amount: float, factor: float) -> float:
    return amount / factor


def _mass_to_concentration(
    mass_mixing_ratio: float, air_density: float, molar_mass: float
) -> float:
    return mass_mixing_ratio * air_density / molar_mass


def _concentration_to_mass(concentration: float, air_density: float, molar_mass: float) -> float:
    return concentration * molar_mass / air_density


def concentrations() -> Conversion:
    """For a host application that holds species as concentrations [mol m-3]."""
    return Conversion(_unchanged, _unchanged)


def molar_mixing_ratios(air_density: VariableDefinition) -> Conversion:
    """For a host application that holds species as molar mixing ratios [mol mol-1].

    `air_density` [mol m-3] is the density of the air that the mixing ratios are
    relative to: dry air for mixing ratios in dry air.
    """
    return Conversion(_multiply, _divide, [air_density])


def mass_mixing_ratios(
    air_density: VariableDefinition, molar_masses: Mapping[str, float]
) -> Conversion:
    """For a host application that holds species as mass mixing ratios [kg kg-1].

    `air_density` [kg m-3] is the mass density of the air that the mixing ratios are
    relative to: dry air for mixing ratios in dry air. `molar_masses` gives the molar
    mass [kg mol-1] of each species, by MICM species name.
    """
    return Conversion(_mass_to_concentration, _concentration_to_mass, [air_density, molar_masses])
