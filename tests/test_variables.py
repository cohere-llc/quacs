# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of variable definitions."""

from __future__ import annotations

import dataclasses

import pytest

from quacs import (
    HOST_SIZED,
    PerCell,
    PerColumn,
    PerDomain,
    PerInterface,
    VariableDefinition,
    VariableSpec,
    define,
)
from quacs.shapes import GridShape
from quacs.variables import Permissions, is_definition


class ozone(PerCell[float]):
    """Ozone mixing ratio,
    as a fraction of the air.

    Only the first paragraph is the description.
    """

    units = "mol mol-1"
    transported = True
    molar_mass = 0.0479982


def test_class_is_the_definition() -> None:
    assert ozone.name == "ozone"
    assert ozone.shape is GridShape.CELL
    assert ozone.dtype == "float"
    assert ozone.units == "mol mol-1"
    assert ozone.description == "Ozone mixing ratio, as a fraction of the air."
    assert ozone.transported
    assert ozone.molar_mass == 0.0479982
    assert ozone.own() == VariableSpec(
        "ozone",
        GridShape.CELL,
        "float",
        "mol mol-1",
        "Ozone mixing ratio, as a fraction of the air.",
        Permissions.OWN,
        transported=True,
    )


def test_request_has_the_definition_it_was_made_from() -> None:
    request = ozone.update()
    assert request.definition is ozone
    assert dataclasses.replace(request, requested_by="chemistry").definition is ozone
    direct = VariableSpec(
        "ozone",
        GridShape.CELL,
        "float",
        "mol mol-1",
        "Ozone mixing ratio, as a fraction of the air.",
        Permissions.UPDATE,
    )
    assert direct.definition is None
    # The definition is not part of what makes two requests the same.
    assert direct == request
    assert hash(direct) == hash(request)


def test_shape_and_type_of_values_come_from_the_base_class() -> None:
    class updates(PerInterface[int]):
        units = "1"

    class is_daytime(PerColumn[bool]):
        units = "1"

    class time_step(PerDomain):
        units = "s"

    assert (updates.shape, updates.dtype) == (GridShape.INTERFACE, "int")
    assert (is_daytime.shape, is_daytime.dtype) == (GridShape.COLUMN, "bool")
    assert (time_step.shape, time_step.dtype) == (GridShape.DOMAIN, "float")
    assert updates.description == ""
    assert not updates.transported


def test_name_and_description_can_be_set() -> None:
    class O3(PerCell[float]):
        """Not the description"""

        name = "ozone"
        units = "mol mol-1"
        description = "Ozone"

    assert O3.name == "ozone"
    assert O3.description == "Ozone"
    assert O3.read_only().name == "ozone"


def test_definition_can_be_derived_from_another() -> None:
    class Species(PerCell[float]):
        units = "mol mol-1"
        transported = True
        phase = "gas"

    class nitrogen_dioxide(Species):
        """Nitrogen dioxide mixing ratio"""

        molar_mass = 0.0460055

    class updates(PerCell[int]):
        units = "1"

    class chemistry_updates(updates):
        pass

    assert nitrogen_dioxide.name == "nitrogen_dioxide"
    assert nitrogen_dioxide.units == "mol mol-1"
    assert nitrogen_dioxide.description == "Nitrogen dioxide mixing ratio"
    assert nitrogen_dioxide.own().transported
    assert (nitrogen_dioxide.phase, nitrogen_dioxide.molar_mass) == ("gas", 0.0460055)
    assert chemistry_updates.dtype == "int"


def test_definitions_that_break_the_rules_are_reported() -> None:
    with pytest.raises(TypeError, match="'no_units' needs `units`"):

        class no_units(PerCell[float]):
            pass

    with pytest.raises(TypeError, match="'text' cannot hold values of type <class 'str'>"):

        class text(PerCell[str]):
            units = "1"

    with pytest.raises(TypeError, match="'no_shape' has no shape. Derive it from PerCell"):

        class no_shape(VariableDefinition[float]):
            units = "1"

    with pytest.raises(ValueError, match="'flux' cannot be transported"):

        class flux(PerInterface[float]):
            units = "1"
            transported = True

    with pytest.raises(ValueError, match="'count' cannot be transported"):

        class count(PerCell[int]):
            units = "1"
            transported = True

    with pytest.raises(TypeError, match="'ozone' is a definition"):
        ozone()


def test_extra_dimension_is_part_of_a_request() -> None:
    class soil_moisture(PerColumn[float]):
        units = "m3 m-3"
        extra_dimension = 4

    assert soil_moisture.update().extra_dimension == 4
    assert ozone.own().extra_dimension is None
    made = define("bins", PerCell[float], units="1", extra_dimension=HOST_SIZED)
    assert made.read_only().extra_dimension == HOST_SIZED


def test_extra_dimensions_that_break_the_rules_are_reported() -> None:
    for size in (0, -2, 2.0, True, "4"):
        with pytest.raises(TypeError, match="Give the number of values, or `HOST_SIZED`"):
            define("layers", PerColumn[float], units="1", extra_dimension=size)
    with pytest.raises(ValueError, match="'steps' cannot have an extra dimension"):
        define("steps", PerDomain[float], units="s", extra_dimension=2)
    with pytest.raises(ValueError, match="'tracer' cannot have an extra dimension"):
        define("tracer", PerCell[float], units="1", transported=True, extra_dimension=2)
    with pytest.raises(ValueError, match="'rates' is sized by the host application"):
        define("rates", PerCell[float], units="s-1", hook_scoped=True, extra_dimension=HOST_SIZED)


def test_define_makes_the_same_definition_as_a_class() -> None:
    made = define(
        "ozone",
        PerCell[float],
        units="mol mol-1",
        description="Ozone mixing ratio, as a fraction of the air.",
        transported=True,
        molar_mass=0.0479982,
    )
    assert is_definition(made)
    assert made.own() == ozone.own()
    assert made.molar_mass == 0.0479982  # type: ignore[attr-defined]
    assert define("n", PerColumn[int], units="1").read_only() == VariableSpec(
        "n", GridShape.COLUMN, "int", "1", "", Permissions.READ_ONLY
    )
    with pytest.raises(ValueError, match="'flux' cannot be transported"):
        define("flux", PerInterface[float], units="1", transported=True)


def test_only_definitions_are_definitions() -> None:
    assert is_definition(ozone)
    assert not is_definition(PerCell)
    assert not is_definition(PerCell[float])
    assert not is_definition(VariableDefinition)
    assert not is_definition("ozone")
    assert not is_definition(ozone.own())
