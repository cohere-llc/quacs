# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Grid concepts for use by parameterizations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, overload

from quacs.grouped import Group, VariableGroup
from quacs.hook_scoped import HookScopedVariable
from quacs.local import LocalVariable
from quacs.mapped import MappedVariable
from quacs.variables import Definition, is_definition


class Variable[T = float](Protocol):
    """A variable that describes a property at the midpoint of a grid cell, of the
    grid cell as a whole, or of an entire column.

    In a `for_each_cell` function, the grid cell is the one the function is being applied
    to. In a `for_each_column` function, it is the column's currently selected grid cell.
    A variable with one value per column has that value regardless of the selected cell.

    In a `for_each_interface` function, the grid cell is the one above or below the
    interface, chosen by wrapping the variable with `above()` or `below()` in the call.
    There is no grid cell above the upper-most interface or below the lower-most one.
    There, the function receives `None` in place of the `Variable`.

    `T` is the Python type of the variable's values: `float`, `int`, or `bool`, matching
    the `dtype` the variable was registered with.

    A variable with an extra dimension has several values at each place. `index` says
    which one, starting at 0. It must be given for a variable with an extra dimension,
    and only for one.
    """

    def get(self, index: int | None = None) -> T:
        """Returns the value of the variable.

        The returned number is a copy. Changing it does not change the host variable.

        Raises `IndexError` if `index` is outside of the variable's extra dimension.
        """
        ...

    def set(self, value: T, index: int | None = None) -> None:
        """Writes `value` directly to the host's storage for the variable.

        `value` must have the variable's type, except that an `int` can be given for a
        `float` variable. The host stores it with its own precision.

        Raises `ReadOnlyVariableError` if the function is not allowed to set the variable,
        and `IndexError` if `index` is outside of the variable's extra dimension.
        """
        ...

    def size(self) -> int:
        """Returns the number of values in the variable's extra dimension.

        Only a variable with an extra dimension has a size.
        """
        ...


class InterfaceVariable[T = float](Protocol):
    """A variable that describes a property of a horizontal interface: between two grid
    cells, between the lower-most grid cell and the surface, or between the upper-most
    grid cell and space above the model top.

    In a `for_each_interface` function, the interface is the one the function is being
    applied to. In a `for_each_cell` or `for_each_column` function, it is the interface
    at the top or bottom of the grid cell, chosen by wrapping the variable with `upper()`
    or `lower()` in the call.

    `T` is the Python type of the variable's values: `float`, `int`, or `bool`, matching
    the `dtype` the variable was registered with.

    `index` is as for `Variable`.
    """

    def get(self, index: int | None = None) -> T:
        """Returns the value of the interface variable.

        The returned number is a copy. Changing it does not change the host variable.

        Raises `IndexError` if `index` is outside of the variable's extra dimension.
        """
        ...

    def set(self, value: T, index: int | None = None) -> None:
        """Writes the `value` directly to the host's storage for the variable.

        `value` must have the variable's type, except that an `int` can be given for a
        `float` variable. The host stores in with its own precision.

        Raises `ReadOnlyVariableError` if the function is not allowed to set the variable,
        and `IndexError` if `index` is outside of the variable's extra dimension.
        """
        ...

    def size(self) -> int:
        """Returns the number of values in the variable's extra dimension.

        Only a variable with an extra dimension has a size.
        """
        ...


class Column(Protocol):
    """A column of vertically stacked grid cells, one of which is selected."""

    def step_toward_surface(self, count: int = 1) -> None:
        """Advance the selected grid cell toward the surface by `count` cells."""
        ...

    def step_toward_model_top(self, count: int = 1) -> None:
        """Advance the selected grid cell toward the model top by `count` cells."""
        ...

    def select_surface_cell(self) -> None:
        """Select the cell nearest the surface."""
        ...

    def select_model_top(self) -> None:
        """Select the cell nearest the model top."""
        ...

    def at_surface(self, buffer: int = 0) -> bool:
        """Returns whether the selected cell is within `buffer` cells of the cell nearest the surface."""
        ...

    def at_model_top(self, buffer: int = 0) -> bool:
        """Returns whether the selected cell is within `buffer` cells of the cell nearest the model top."""
        ...


@dataclass(frozen=True)
class Adjacent:
    """Names a variable at a location next to the one a function is applied to.

    Create these with `above`, `below`, `upper`, and `lower`.

    `definition` is the definition of the variable, if it was named by its definition.
    """

    name: str
    side: Literal["above", "below", "upper", "lower"]
    definition: Definition | None = field(default=None, compare=False, repr=False)


def _adjacent(
    variable: str | Definition | VariableGroup,
    side: Literal["above", "below", "upper", "lower"],
) -> Adjacent | VariableGroup:
    if isinstance(variable, VariableGroup):
        return variable.at(side)
    if is_definition(variable):
        return Adjacent(variable.name, side, variable)
    return Adjacent(variable, side)


@overload
def above(variable: str | Definition) -> Adjacent: ...
@overload
def above(variable: VariableGroup) -> VariableGroup: ...
def above(variable: str | Definition | VariableGroup) -> Adjacent | VariableGroup:
    """In a `for_each_interface` call, names a variable, or a group of variables, in the
    grid cell above the interface."""
    return _adjacent(variable, "above")


@overload
def below(variable: str | Definition) -> Adjacent: ...
@overload
def below(variable: VariableGroup) -> VariableGroup: ...
def below(variable: str | Definition | VariableGroup) -> Adjacent | VariableGroup:
    """In a `for_each_interface` call, names a variable, or a group of variables, in the
    grid cell below the interface."""
    return _adjacent(variable, "below")


@overload
def upper(variable: str | Definition) -> Adjacent: ...
@overload
def upper(variable: VariableGroup) -> VariableGroup: ...
def upper(variable: str | Definition | VariableGroup) -> Adjacent | VariableGroup:
    """In a `for_each_cell` or `for_each_column` call, names a variable, or a group of
    variables, at the upper interface of the grid cell.

    In the inputs of a `Mapped`, names a variable at the upper interface of the grid
    cell that the mapped variable is for.
    """
    return _adjacent(variable, "upper")


@overload
def lower(variable: str | Definition) -> Adjacent: ...
@overload
def lower(variable: VariableGroup) -> VariableGroup: ...
def lower(variable: str | Definition | VariableGroup) -> Adjacent | VariableGroup:
    """In a `for_each_cell` or `for_each_column` call, names a variable, or a group of
    variables, at the lower interface of a grid cell.

    In the inputs of a `Mapped`, names a variable at the lower interface of the grid
    cell that the mapped variable is for.
    """
    return _adjacent(variable, "lower")


# The types of function arguments for a variable at a location next to the one the
# function is applied to. `V` is the definition of the variable:
#
#     def react(flux_in: Upper[variables.actinic_flux], ...) -> None: ...
#
# `Upper` and `Lower` are the interfaces of a grid cell, in a `for_each_cell` or
# `for_each_column` function. `Above` and `Below` are the grid cells next to an
# interface, in a `for_each_interface` function. They are `None` where there is no
# such grid cell.
type Upper[V] = V
type Lower[V] = V
type Above[V] = V | None
type Below[V] = V | None


# A single value, used for allowable scalar types of `for_each_*` arguments`
type Scalar = float | int | bool

# The `Argument` type is used to allow passing in non-constant values into
# `for_each_*` functions. A `LocalVariable` can only be passed to `for_each_column`.
type Argument = (
    str
    | Adjacent
    | LocalVariable
    | HookScopedVariable
    | MappedVariable
    | Group
    | float
    | int
    | bool
)
