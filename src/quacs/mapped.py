# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Mapped variables: variables that are calculated from the host application's variables.

A host application may hold a property in other units than the parameterizations use,
or as several variables that the property can be calculated from. A mapped variable
gives such a property to the parameterizations. Its value is calculated when a function
reads it, and when a function sets it, the value is converted and stored in a variable
of the host application.

These are the forms that QUACS passes on to a host adapter. A configuration describes
mapped variables with `quacs.mapping.Mapped`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from quacs.shapes import GridShape

if TYPE_CHECKING:
    from quacs.variables import Definition

type Side = Literal["above", "below", "upper", "lower"]

# The sides that a variable can be read from by a mapped variable, by the shapes of the
# mapped variable and of the variable it reads. Only variables with levels are listed.
INPUT_SIDES: dict[tuple[GridShape, GridShape], tuple[Side | None, ...]] = {
    (GridShape.CELL, GridShape.CELL): (None,),
    (GridShape.CELL, GridShape.INTERFACE): ("upper", "lower"),
    (GridShape.INTERFACE, GridShape.INTERFACE): (None,),
}

READ_ONLY_REASON = (
    "its value is calculated from variables of the host application, and its mapping has "
    "no `write` function to convert a value back."
)


@dataclass(frozen=True)
class Input:
    """A variable of the host application that a mapped variable reads.

    `name` is the host application's name for it. `side` is as for `Adjacent`, relative
    to the place of the mapped variable. `index` selects one value of a variable with an
    extra dimension.
    """

    name: str
    side: Side | None = None
    index: int | None = None


@dataclass(frozen=True, eq=False)
class MappedVariable:
    """A mapped variable, as a host adapter receives it in a `for_each_*` call.

    `name` is the name that the parameterizations use. The host application has no
    variable of that name.

    `read` is called with the value of each of `inputs`, in order, at the place the
    function is applied to. It returns the value of the variable. An input is a variable
    of the host application, another mapped variable, or a number.

    `write` is called with the value to set, followed by the values of `inputs`. It
    returns the value to store in `target`, which is the host application's name for the
    variable that holds the property. A mapped variable without `write` is read-only:
    `set` must raise `ReadOnlyVariableError`.

    `side` is as for `Adjacent`. It is `None` for a variable at the place the function
    is applied to.

    A mapped variable with one value for the whole domain is passed to the function as
    its value.
    """

    name: str
    shape: GridShape
    read: Callable[..., Any]
    inputs: tuple[Input | MappedVariable | float | int | bool, ...]
    write: Callable[..., Any] | None = None
    target: str | None = None
    side: Side | None = None

    def at(self, side: Side) -> MappedVariable:
        """Returns the variable at a location next to the one a function is applied to."""
        return dataclasses.replace(self, side=side)


@dataclass(frozen=True)
class Sources:
    """The variables of the host application behind a mapped variable.

    `reads` has the definition and the host application's name of every variable that
    is read to calculate it, including those that other mapped variables read for it.
    `target` is the variable that a value is stored in, if the mapped variable can be set.
    """

    reads: tuple[tuple[Definition, str], ...]
    target: tuple[Definition, str] | None = None


@dataclass(frozen=True)
class VariableMap:
    """How the host application provides the variables that the parameterizations use.

    `names` has the host application's name for each variable that it holds under
    another name. `mapped` has the variables that are calculated from the host
    application's variables, and `sources` has the variables each one is calculated
    from. All three are by the name that the parameterizations use.

    Make one from a configuration with `quacs.mapping.variable_map`.
    """

    names: Mapping[str, str] = field(default_factory=dict)
    mapped: Mapping[str, MappedVariable] = field(default_factory=dict)
    sources: Mapping[str, Sources] = field(default_factory=dict)

    def host_name(self, name: str) -> str:
        """The host application's name for a variable that it holds."""
        return self.names.get(name, name)
