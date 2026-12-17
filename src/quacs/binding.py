# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Finds the variable for each argument of a function passed to a `for_each_*` operation.

The type of an argument says which variable it is:

- a variable definition, for a variable at the place the function is applied to;
- `Upper`, `Lower`, `Above` or `Below` of a definition, for a variable next to it;
- `Annotated[float, definition]`, for a variable with one value for the whole domain,
  which the function receives as a number.

Any argument can also be given by name in the call. This allows a function to be passed
plain numbers and local variables.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal

from quacs.accessors import Above, Adjacent, Argument, Below, Lower, Upper
from quacs.grouped import VariableGroup
from quacs.operations import Operation
from quacs.shapes import GridShape
from quacs.variables import Definition, is_definition

_SIDES: dict[Any, Literal["above", "below", "upper", "lower"]] = {
    Upper: "upper",
    Lower: "lower",
    Above: "above",
    Below: "below",
}

# For each function seen so far: its global names, which are kept so that the key stays
# valid, the types of its parameters as they were written, and for each of its
# parameters, the name and what its type says it is.
_BOUND: dict[
    Any,
    tuple[dict[str, Any], dict[str, Any], list[tuple[str, Argument | VariableGroup | None]]],
] = {}


def bind(
    operation: Operation,
    func: Callable[..., None],
    named: Mapping[str, Argument | Definition | VariableGroup],
) -> list[Argument | Definition | VariableGroup]:
    """Returns what to pass to a `for_each_*` operation for each parameter of `func`.

    `named` has the arguments that were given by name in the call. They come first:
    the type of a parameter is used only if it is not in `named`.

    Raises `TypeError` if nothing says what a parameter is, or `named` has a name that is
    not a parameter.
    """
    code = getattr(func, "__code__", None)
    key = (operation, code, id(getattr(func, "__globals__", None)))
    written = getattr(func, "__annotations__", {})
    bound = _BOUND.get(key)
    # Functions made by the same lines of code can still be given different types.
    if bound is not None and bound[1] == written:
        pairs = bound[2]
    else:
        parameters = _parameters(operation, func)
        if all(name in named for name in parameters):
            # The types are not needed, so they need not be readable.
            pairs = [(name, None) for name in parameters]
        else:
            hints = _hints(func)
            pairs = [(name, _from_type(func, name, hints.get(name))) for name in parameters]
            if code is not None:
                _BOUND[key] = (func.__globals__, dict(written), pairs)

    if len(named) > 0:
        names = {name for name, _ in pairs}
        if unknown := [name for name in named if name not in names]:
            raise TypeError(
                f"'{func.__name__}' was given {unknown} by name, but its parameters are "
                f"{sorted(names)}."
            )
    arguments: list[Argument | Definition | VariableGroup] = []
    for name, from_type in pairs:
        if name in named:
            arguments.append(named[name])
        elif from_type is None:
            if operation == "column" and name == "start":
                raise TypeError(
                    f"The parameter 'start' of '{func.__name__}' cannot be passed by name, "
                    f"because `start` says where for_each_column starts. Rename it."
                )
            raise TypeError(
                f"Nothing says what the parameter '{name}' of '{func.__name__}' is. Give it "
                f"a variable definition as its type, or pass it by name: {name}=..."
            )
        else:
            arguments.append(from_type)
    return arguments


def _parameters(operation: Operation, func: Callable[..., None]) -> list[str]:
    """The names of the parameters of `func` that the operation gives values for."""
    parameters = list(inspect.signature(func).parameters.values())
    for parameter in parameters:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise TypeError(
                f"'{func.__name__}' takes any number of arguments, so its variables "
                f"cannot be found from its parameters. Pass them in order instead."
            )
    names = [parameter.name for parameter in parameters]
    if operation == "column":
        if len(names) == 0:
            raise TypeError(f"'{func.__name__}' needs a first parameter for the column.")
        names = names[1:]
    return names


def _hints(func: Callable[..., None]) -> dict[str, Any]:
    try:
        return typing.get_type_hints(func, include_extras=True)
    except Exception as error:
        raise TypeError(
            f"The types of the parameters of '{func.__name__}' could not be read: {error}. "
            f"In a module with `from __future__ import annotations`, they can only use "
            f"names that are defined at the top of the module."
        ) from error


def _group(hint: Any) -> VariableGroup | None:
    """The group of variables that a type is annotated with, if any."""
    if typing.get_origin(hint) is Annotated:
        for metadata in hint.__metadata__:
            if isinstance(metadata, VariableGroup):
                return metadata
    return None


def _from_type(func: Callable[..., None], name: str, hint: Any) -> Argument | VariableGroup | None:
    """What the type of a parameter says the parameter is, if anything."""
    origin = typing.get_origin(hint)
    if origin in _SIDES:
        (definition,) = typing.get_args(hint)
        if (group := _group(definition)) is not None:
            return group.at(_SIDES[origin])
        if not is_definition(definition):
            raise TypeError(
                f"The parameter '{name}' of '{func.__name__}' is {origin.__name__} of "
                f"{definition!r}, which is not a variable definition."
            )
        return Adjacent(definition.name, _SIDES[origin])
    if origin is Annotated:
        if (group := _group(hint)) is not None:
            return group
        for metadata in hint.__metadata__:
            if is_definition(metadata):
                return str(metadata.name)
        return _from_type(func, name, hint.__origin__)
    if is_definition(hint):
        if hint.shape is GridShape.DOMAIN:
            raise TypeError(
                f"The parameter '{name}' of '{func.__name__}' is the variable "
                f"'{hint.name}', which has one value for the whole domain. The function "
                f"receives the value as a number, so the type must say so: "
                f"Annotated[float, {hint.name}]."
            )
        return str(hint.name)
    return None
