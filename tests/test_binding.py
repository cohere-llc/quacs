# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of functions whose parameter types say which variables they are applied to."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Annotated, Any

import numpy as np
import pytest

from quacs import (
    LocalVariable,
    PerCell,
    PerColumn,
    PerDomain,
    PerInterface,
    QuacsState,
    VariableSpec,
)
from quacs.accessors import Above, Below, Column, Lower, Upper, Variable, upper
from quacs.array_host import ArrayHostAdapter
from quacs.shapes import GridShape
from quacs.variables import Definition

NCOLUMNS = 3
NLEVELS = 4


class source(PerCell[float]):
    units = "1"


class result(PerCell[float]):
    units = "1"


class other(PerCell[float]):
    units = "1"


class visits(PerCell[int]):
    units = "1"


class flux(PerInterface[float]):
    units = "1"


class total(PerColumn[float]):
    units = "1"


class factor(PerDomain[float]):
    units = "1"


class Host(ArrayHostAdapter):
    """A host with a variable of each kind. It calls `source` by another name."""

    def __init__(self, compiled: bool) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        cells = (NCOLUMNS, NLEVELS)
        self.arrays: dict[str, np.ndarray] = {
            "host_source": np.linspace(0.1, 1.2, NCOLUMNS * NLEVELS).reshape(cells),
            "result": np.zeros(cells),
            "other": np.full(cells, 100.0),
            "visits": np.zeros(cells, dtype=np.int32),
            "flux": np.arange(NCOLUMNS * (NLEVELS + 1), dtype=np.float64).reshape(
                NCOLUMNS, NLEVELS + 1
            ),
            "total": np.zeros(NCOLUMNS),
            "factor": np.array(3.0),
        }
        self.shapes = {
            "host_source": GridShape.CELL,
            "result": GridShape.CELL,
            "other": GridShape.CELL,
            "visits": GridShape.CELL,
            "flux": GridShape.INTERFACE,
            "total": GridShape.COLUMN,
            "factor": GridShape.DOMAIN,
        }

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self.shapes

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        raise NotImplementedError


def state(host: Host) -> QuacsState:
    return QuacsState(host, {"source": "host_source"})


def scale(
    offset: float,
    count: visits,
    out: result,
    multiplier: Annotated[float, factor],
    value: source,
) -> None:
    out.set(multiplier * value.get() + offset)
    count.set(count.get() + 1)


@pytest.mark.parametrize("compiled", [False, True])
def test_types_say_which_variables_a_function_is_applied_to(compiled: bool) -> None:
    host = Host(compiled)
    state(host).for_each_cell(scale, offset=0.5)
    np.testing.assert_array_equal(host.arrays["result"], 3.0 * host.arrays["host_source"] + 0.5)
    np.testing.assert_array_equal(host.arrays["visits"], 1)

    in_order = Host(compiled)
    state(in_order).for_each_cell(scale, 0.5, visits, result, factor, source)
    np.testing.assert_array_equal(in_order.arrays["result"], host.arrays["result"])
    np.testing.assert_array_equal(in_order.arrays["visits"], 1)


@pytest.mark.parametrize("compiled", [False, True])
def test_argument_given_by_name_comes_before_the_type(compiled: bool) -> None:
    host = Host(compiled)
    # `value` is `other` in place of `source`, and `multiplier` is a number.
    state(host).for_each_cell(scale, offset=0.5, value=other, multiplier=2.0)
    np.testing.assert_array_equal(host.arrays["result"], 200.5)


def difference(out: result, above: Upper[flux], below: Lower[flux]) -> None:
    out.set(above.get() - 2.0 * below.get())


def neighbors(at: flux, above: Above[source], below: Below[source]) -> None:
    value = 0.0
    if above is not None:
        value += above.get()
    if below is not None:
        value -= 2.0 * below.get()
    at.set(value)


@pytest.mark.parametrize("compiled", [False, True])
def test_types_say_which_side_of_a_cell_or_interface(compiled: bool) -> None:
    host = Host(compiled)
    interfaces = host.arrays["flux"].copy()
    state(host).for_each_cell(difference)
    np.testing.assert_array_equal(
        host.arrays["result"], interfaces[:, 1:] - 2.0 * interfaces[:, :-1]
    )

    state(host).for_each_interface(neighbors)
    cells = host.arrays["host_source"]
    expected = np.zeros((NCOLUMNS, NLEVELS + 1))
    expected[:, :-1] += cells
    expected[:, 1:] -= 2.0 * cells
    np.testing.assert_array_equal(host.arrays["flux"], expected)


def add_up(
    column: Column,
    out: total,
    value: source,
    running: result,
    scratch: Variable,
    top: Upper[flux],
) -> None:
    """Sets `running` to the sum of `source` from the starting cell to each cell."""
    out.set(top.get())
    current = 0.0
    while True:
        current += value.get()
        scratch.set(current)
        running.set(scratch.get())
        if column.at_surface():
            break
        column.step_toward_surface()


@pytest.mark.parametrize("compiled", [False, True])
def test_column_function_takes_its_variables_after_the_column(compiled: bool) -> None:
    host = Host(compiled)
    scratch = LocalVariable(np.zeros(NLEVELS))
    state(host).for_each_column(add_up, start="model_top", scratch=scratch)
    downward = np.cumsum(host.arrays["host_source"][:, ::-1], axis=1)[:, ::-1]
    np.testing.assert_allclose(host.arrays["result"], downward, rtol=1e-15)
    np.testing.assert_array_equal(host.arrays["total"], host.arrays["flux"][:, -1])


def copy_to(target: Definition) -> Callable[..., None]:
    """A function that sets `target`. Every call returns a function made by the same
    lines of code, with a different type for its first parameter."""

    def kernel(out: Any, value: source) -> None:
        out.set(value.get())

    kernel.__annotations__["out"] = target
    return kernel


@pytest.mark.parametrize("compiled", [False, True])
def test_each_function_is_applied_to_its_own_variables(compiled: bool) -> None:
    host = Host(compiled)
    state(host).for_each_cell(copy_to(result))
    state(host).for_each_cell(copy_to(other))
    np.testing.assert_array_equal(host.arrays["result"], host.arrays["host_source"])
    np.testing.assert_array_equal(host.arrays["other"], host.arrays["host_source"])


def test_arguments_that_cannot_be_found_are_reported() -> None:
    host = Host(compiled=False)

    def untyped(out: result, value) -> None:  # type: ignore[no-untyped-def]
        pass

    with pytest.raises(TypeError, match="Nothing says what the parameter 'value' of 'untyped'"):
        state(host).for_each_cell(untyped)
    with pytest.raises(TypeError, match=r"'untyped' was given \['values'\] by name"):
        state(host).for_each_cell(untyped, values=source)
    with pytest.raises(TypeError, match=r"both in order and by name \(value\)"):
        state(host).for_each_cell(untyped, result, value=source)

    def whole_domain(out: result, multiplier: factor) -> None:
        pass

    with pytest.raises(TypeError, match=r"Annotated\[float, factor\]"):
        state(host).for_each_cell(whole_domain)

    local = source

    def local_name(out: result, value: local) -> None:  # type: ignore[valid-type]
        pass

    with pytest.raises(TypeError, match="'local_name' could not be read: name 'local'"):
        state(host).for_each_cell(local_name)
    # The types are not read when every argument is given by name.
    state(host).for_each_cell(local_name, out=result, value=source)

    def any_number(*values: source) -> None:
        pass

    with pytest.raises(TypeError, match="'any_number' takes any number of arguments"):
        state(host).for_each_cell(any_number)

    def not_a_definition(out: result, above: Upper[float]) -> None:
        pass

    with pytest.raises(TypeError, match="'above' of 'not_a_definition' is Upper of"):
        state(host).for_each_cell(not_a_definition)

    def named_start(column: Column, start: float) -> None:
        pass

    with pytest.raises(TypeError, match="'start' of 'named_start' cannot be passed by name"):
        state(host).for_each_column(named_start)
    with pytest.raises(TypeError, match="needs a first parameter for the column"):
        state(host).for_each_column(lambda: None)


def test_side_of_a_definition_can_be_given_in_the_call() -> None:
    host = Host(compiled=False)
    interfaces = host.arrays["flux"].copy()

    def top(out: Variable, above: Variable) -> None:
        out.set(above.get())

    state(host).for_each_cell(top, result, upper(flux))
    np.testing.assert_array_equal(host.arrays["result"], interfaces[:, 1:])
