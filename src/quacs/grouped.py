# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Groups of variables: several variables that a function receives as one argument.

Some data are held as many variables that belong together, like the amount of each
species in each size section of an aerosol. A group passes them to a function as one
argument. The argument has the methods that the group defines, which read and set the
variables for the function. The function then does not depend on which variables
there are.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self

from quacs.hook_scoped import HookScopedVariable
from quacs.mapped import MappedVariable, Side
from quacs.shapes import GridShape
from quacs.variables import Definition, VariableSpec, is_definition

if TYPE_CHECKING:
    from quacs.accessors import Adjacent

# Names that a method of a group cannot have, because every argument of a function has
# them already, or the engines use them.
RESERVED_NAMES = frozenset(
    {
        "get",
        "set",
        "size",
        "exists",
        "members",
        "state",
        "position",
        "count",
        "index",
        "step_toward_surface",
        "step_toward_model_top",
        "select_surface_cell",
        "select_model_top",
        "at_surface",
        "at_model_top",
    }
)

READ_ONLY_REASON = (
    "one of the variables of the group cannot be set by this function. It is read-only "
    "in this operation, or its mapping has no `write` function."
)


@dataclass(frozen=True, eq=False)
class Group:
    """A group of variables, as a host adapter receives it in a `for_each_*` call.

    `name` is used in error messages. `members` are the variables, by the names and in
    the forms that a host adapter receives any variable. A member that is next to the
    place the function is applied to says so itself. `side` is that side, as for
    `Adjacent`, or `None`. Where a member does not exist, the function receives `None`
    in place of the group.

    The function is passed one argument for the group. For each entry of `methods`, the
    argument has a method of that name. Calling it calls the entry with a tuple that
    holds what the function would receive for each member, in order, followed by the
    arguments of the call. It returns what the entry returns.
    """

    name: str
    members: tuple[str | Adjacent | HookScopedVariable | MappedVariable, ...]
    methods: Mapping[str, Callable[..., Any]]
    side: Side | None = None


class VariableGroup:
    """Variables that a function passed to a `for_each_*` operation receives as one
    argument, with methods of its own.

    `name` is used in error messages. `members` are the definitions of the variables.

    `methods` gives the methods of the argument, by name. Each is a function that is
    called with a tuple of the accessors of the members, in order, followed by the
    arguments that the method was called with:

    ```
    def total(members):
        return members[0].get() + members[1].get()

    def scale(members, factor):
        members[0].set(factor * members[0].get())
        members[1].set(factor * members[1].get())

    water = VariableGroup("water", [vapor, liquid], {"total": total, "scale": scale})

    def halve(water):
        if water.total() > 1.0e-3:
            water.scale(0.5)

    state.for_each_cell(halve, water=water)
    ```

    A member with one value for the whole domain is in the tuple as its value. The
    methods follow the rules for functions passed to `for_each_*` operations, and are
    compiled with them. They take their arguments in order, and none can be left out.

    A group is used like a variable. It is passed in order or by name in the call, or
    the type of the function's argument says which group it is:
    `Annotated[Any, water]`. In a `for_each_interface` call it is wrapped with `above()`
    or `below()`, or the type is `Above[Annotated[Any, water]]`, and the function
    receives `None` where there is no such grid cell. A group of variables with one
    value per interface is wrapped with `upper()` or `lower()` in the other operations.

    A parameterization requests the members with `read_only()`, `update()` or `own()`,
    which return a request for each member. A member with one value for the whole
    domain is always requested read-only, because only the host application can set it.
    """

    def __init__(
        self,
        name: str,
        members: Sequence[Definition],
        methods: Mapping[str, Callable[..., Any]],
    ) -> None:
        self.name = name
        self.members = tuple(members)
        self.methods = dict(methods)
        self.side: Side | None = None
        for member in self.members:
            if not is_definition(member):
                raise TypeError(
                    f"The members of group '{name}' must be variable definitions, not {member!r}."
                )
        for method_name, method in self.methods.items():
            _check_method(name, method_name, method)

    def at(self, side: Literal["above", "below", "upper", "lower"]) -> Self:
        """Returns the group at a location next to the one a function is applied to."""
        group = copy.copy(self)
        group.side = side
        return group

    def read_only(self) -> list[VariableSpec]:
        """Requests the members for a parameterization that only reads them."""
        return [member.read_only() for member in self.members]

    def update(self) -> list[VariableSpec]:
        """Requests the members for a parameterization that adjusts their values."""
        return [
            member.read_only() if member.shape is GridShape.DOMAIN else member.update()
            for member in self.members
        ]

    def own(self) -> list[VariableSpec]:
        """Requests the members for a parameterization that is responsible for setting
        their values."""
        return [
            member.read_only() if member.shape is GridShape.DOMAIN else member.own()
            for member in self.members
        ]


def _check_method(group: str, name: str, method: object) -> None:
    """Checks that a function can be a method of a group."""
    problem = f"Method '{name}' of group '{group}'"
    if not name.isidentifier() or name.startswith("_") or name in RESERVED_NAMES:
        raise ValueError(
            f"{problem} cannot have that name. Use a name that does not start with '_' "
            f"and is not one of: {', '.join(sorted(RESERVED_NAMES))}."
        )
    if not callable(method):
        raise TypeError(f"{problem} must be a function, not {method!r}.")
    parameters = list(inspect.signature(method).parameters.values())
    plain = all(
        parameter.kind is parameter.POSITIONAL_OR_KEYWORD and parameter.default is parameter.empty
        for parameter in parameters
    )
    if len(parameters) == 0 or not plain:
        raise TypeError(
            f"{problem} must take the members of the group, followed by its own arguments "
            f"in order, with no default values."
        )
