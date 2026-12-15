# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of the rules the registry applies to the variables of a parameterization."""

from __future__ import annotations

import pytest

from quacs import HOST_SIZED, PerCell, PerColumn, QuacsState, VariableSpec
from quacs.mapping import variable_map
from quacs.registry import ParameterizationRegistry
from quacs.shapes import GridShape
from quacs.variables import DType, Permissions


class OneVariable:
    name = "one_variable"

    def __init__(self, spec: VariableSpec, name: str = "one_variable") -> None:
        self.name = name
        self._spec = spec

    def register_variables(self) -> list[VariableSpec]:
        return [self._spec]

    def run(self, state: QuacsState) -> None:
        pass


def tracer(shape: GridShape, dtype: DType, permissions: Permissions) -> VariableSpec:
    return VariableSpec("tracer", shape, dtype, "1", "A tracer", permissions, transported=True)


def test_owned_float_cell_variable_can_be_transported() -> None:
    registry = ParameterizationRegistry()
    registry.register(OneVariable(tracer(GridShape.CELL, "float", Permissions.OWN)))
    assert registry.collect_variable_specs()[0].transported


@pytest.mark.parametrize(
    ("shape", "dtype", "permissions"),
    [
        (GridShape.INTERFACE, "float", Permissions.OWN),
        (GridShape.CELL, "int", Permissions.OWN),
        (GridShape.CELL, "float", Permissions.UPDATE),
    ],
)
def test_other_variables_cannot_be_transported(
    shape: GridShape, dtype: DType, permissions: Permissions
) -> None:
    with pytest.raises(ValueError, match="cannot be transported"):
        ParameterizationRegistry().register(OneVariable(tracer(shape, dtype, permissions)))


def test_definition_makes_requests_with_each_permission() -> None:
    class ozone(PerCell[float]):
        """Ozone"""

        units = "mol mol-1"

    assert ozone.own() == VariableSpec(
        "ozone", GridShape.CELL, "float", "mol mol-1", "Ozone", Permissions.OWN
    )
    assert ozone.update().permissions is Permissions.UPDATE
    assert ozone.read_only().permissions is Permissions.READ_ONLY


def test_transported_definition_is_transported_for_its_owner_only() -> None:
    class ozone(PerCell[float]):
        units = "1"
        transported = True

    assert ozone.own().transported
    assert not ozone.update().transported
    assert not ozone.read_only().transported


def test_names_give_the_host_names_of_variables() -> None:
    class temperature(PerCell[float]):
        units = "K"

    class ozone(PerCell[float]):
        units = "1"

    class not_used(PerCell[float]):
        units = "1"

    registry = ParameterizationRegistry()
    registry.register(OneVariable(temperature.read_only(), "first"))
    registry.register(OneVariable(ozone.own(), "second"))
    mapping = variable_map({temperature: "t_host", not_used: "other"})
    assert mapping.names == {"temperature": "t_host", "not_used": "other"}
    specs = registry.collect_variable_specs(mapping)
    assert [spec.name for spec in specs] == ["ozone", "t_host"]


class kelvin(PerCell[float]):
    """Temperature"""

    name = "temperature"
    units = "K"


class celsius(PerCell[float]):
    """Temperature"""

    name = "temperature"
    units = "degC"


def test_names_must_be_given_by_variable_definition() -> None:

    assert variable_map(None).names == {}
    assert variable_map({kelvin: "t_host", celsius: "t_host"}).names == {"temperature": "t_host"}
    with pytest.raises(TypeError, match="for a QUACS variable definition"):
        variable_map({"temperature": "t_host"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="for a QUACS variable definition"):
        variable_map({PerCell: "t_host"})
    with pytest.raises(ValueError, match="'temperature' is mapped in two ways"):
        variable_map({kelvin: "t_host", celsius: "t_air"})


def test_different_definitions_of_one_name_are_reported() -> None:
    registry = ParameterizationRegistry()
    registry.register(OneVariable(kelvin.read_only(), "first"))
    registry.register(OneVariable(kelvin.update(), "same_definition"))
    with pytest.raises(ValueError, match="defined differently by 'first' .* and 'second'"):
        registry.register(OneVariable(celsius.read_only(), "second"))


def test_extra_dimension_sized_by_the_host_cannot_be_owned() -> None:
    class soil_moisture(PerColumn[float]):
        units = "m3 m-3"
        extra_dimension = HOST_SIZED

    registry = ParameterizationRegistry()
    registry.register(OneVariable(soil_moisture.update(), "first"))
    with pytest.raises(ValueError, match="'soil_moisture' is sized by the host application"):
        registry.register(OneVariable(soil_moisture.own(), "second"))


def test_requests_must_agree_on_the_extra_dimension() -> None:
    class layered(PerCell[float]):
        """Temperature"""

        name = "temperature"
        units = "K"
        extra_dimension = 3

    registry = ParameterizationRegistry()
    registry.register(OneVariable(kelvin.read_only(), "first"))
    with pytest.raises(ValueError, match="'second' .*extra dimension of 3"):
        registry.register(OneVariable(layered.read_only(), "second"))
