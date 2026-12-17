# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Host application variable accessor passed to each Parameterization.run().

Provides access to host variables.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

from quacs.accessors import Adjacent, Argument
from quacs.binding import bind
from quacs.grouped import Group, VariableGroup
from quacs.hook_scoped import HookScopedVariable
from quacs.host_adapter import HostAdapter
from quacs.mapped import MappedVariable, VariableMap
from quacs.operations import Operation
from quacs.variables import Definition, is_definition


class QuacsState:
    """Applies parameterization functions over the host grid.

    There are two ways to say which variables a function is applied to.

    1) When the type of a function argument is a variable definition, it is
       passed that variable. Any other variables (e.g., local variables or numbers)
       can be passed to the `for_each_*` function as kwargs:

    ```
    def heat(
        t: variables.temperature,
        sun: variables.cos_solar_zenith_angle,
        time_step: Annotated[float, variables.time_step],
        rate: float,
    ) -> None:
        ...

    state.for_each_cell(heat, rate=3.0)
    ```

    - `Upper[definition]` and `Lower[definition]` are the horizontal interfaces of a
      grid cell, and `Above[definition]` and `Below[definition]` are the grid cells
      adjacent to an interface.
    - `Annotated[float, definition]` must be used to variables with one value for the
      domain.
    - A parameter passed to `for_each_*` functions by name can be anything in the
      valid function arguments list below

    2) All variables can be passed by name to a `for_each_*` function following the
       the function (first argument), in order:

    ```
    def heat(
        temperature: Variable,
        cos_solar_zenith_angle: Variable,
        time_step: float,
        rate: float,
    ) -> None:
        ...

    state.for_each_cell(
        heat,
        variables.temperature,
        variables.cos_solar_zenith_angle,
        variables.time_step,
        self._rate,
    )
    ```

    NOTE: The two forms for binding variables cannot be mixed in one call to `for_each_*`

    Valid Function Arguments
    - A local scalar variable is passed to `func` unchanged.
    - The name or the definition of a variable with one value for the whole domain is
      passed as the variable's current value (read-only).
    - Any other variable name is passed as an accessor for that variable.
    - A `LocalVariable` is passed as an accessor for memory that the parameterization
      owns. Only `for_each_column` takes local variables.

    A hook-scoped variable is named and used like any other variable. Its values are in
    memory that QUACS holds.

    A `VariableGroup` is passed by name in the call, and the function receives one
    argument for all of its variables, with the methods that the group defines.

    A mapped variable is named and used like any other variable. Its value is calculated
    from variables of the host application each time a function reads it. It can only
    be set if its mapping says how to convert a value back.

    A variable with an extra dimension has several values at each place. Its accessor
    takes an index that starts at 0, `get(index)` and `set(value, index)`, and its
    `size()` is the number of values.

    Functions passed to these operations must use only plain numeric code and keep no
    state between calls. They may call other plain Python functions that follow the
    same rules, with plain numbers only. QUACS compiles every one of them, so none of
    them needs to be compiled by the code that defines it. They may capture:

    - Plain numbers that stay constant throughout the run
    - NumPy arrays of numbers that stay constant throughout the run. They can be read
      but not changed.
    - Functions compiled with `numba.jit` and C functions loaded with `ctypes` that
      have their `argtypes` and `restype` set. They may be called with plain numbers
      only. Create each once, outside of the `run()` function.
    """

    def __init__(
        self,
        host_adapter: HostAdapter,
        mapping: VariableMap | Mapping[str, str],
        hook_scoped: Mapping[str, HookScopedVariable] | None = None,
    ) -> None:
        """`mapping` says how the host application provides the variables. A `dict` gives
        the host application's name for each variable that it holds under another name.
        """
        self._host_adapter = host_adapter
        self._mapping = mapping if isinstance(mapping, VariableMap) else VariableMap(mapping)
        self._hook_scoped = {} if hook_scoped is None else hook_scoped

    @property
    def nlevels(self) -> int:
        """The number of cells in a column."""
        return self._host_adapter.nlevels

    def for_each_cell(
        self,
        func: Callable[..., None],
        /,
        *arguments: Argument | Definition | VariableGroup,
        **named: Argument | Definition | VariableGroup,
    ) -> None:
        """Applies `func` to every grid cell in the model domain.

        A variable with one value per interface has the type `Upper[definition]` or
        `Lower[definition]`, or is wrapped with `upper()` or `lower()` in `arguments`.
        No guarantee is made as to the order grid cells are operated on.

        Only variables with one value per grid cell can be set. The others are read-only.
        Use `for_each_column` or `for_each_interface` to set them.
        """
        self._host_adapter.for_each_cell(func, *self._arguments("cell", func, arguments, named))

    def for_each_column(
        self,
        func: Callable[..., None],
        /,
        *arguments: Argument | Definition | VariableGroup,
        start: Literal["surface", "model_top"] = "surface",
        **named: Argument | Definition | VariableGroup,
    ) -> None:
        """Applies `func` to every column in the model domain.

        `func` is called with a `Column`, followed the arguments. A variable with one
        value per interface has the type `Upper[definition]` or `Lower[definition]`, or
        is wrapped with `upper()` or `lower()` in `arguments`. The column's selected grid
        cell starts at `start` and can be moved with `step_toward_surface` or
        `step_toward_model_top`. No guarantee is made of the order columns are operated on.

        A `LocalVariable`, passed by name or in `arguments`, is read and set for the
        selected grid cell like a variable with one value per grid cell. Its memory is
        shared by every column, so `func` must not expect values from an earlier column.
        """
        self._host_adapter.for_each_column(
            func, *self._arguments("column", func, arguments, named), start=start
        )

    def for_each_interface(
        self,
        func: Callable[..., None],
        /,
        *arguments: Argument | Definition | VariableGroup,
        **named: Argument | Definition | VariableGroup,
    ) -> None:
        """Applies `func` to every interface in the model domain, including the surface
        and the model top.

        A variable with one value per grid cell has the type `Above[definition]` or
        `Below[definition]`, or is wrapped with `above()` or `below()` in `arguments`.
        Where there is no such grid cell, `func` recieves `None` in place of the accessor.
        No guarantee is made of the order interfaces are operated on.

        Only variables with one value per interface can be set. The others are read-only.
        Use `for_each_column` or `for_each_cell` to set them.
        """
        self._host_adapter.for_each_interface(
            func, *self._arguments("interface", func, arguments, named)
        )

    def _arguments(
        self,
        operation: Operation,
        func: Callable[..., None],
        arguments: tuple[Argument | Definition | VariableGroup, ...],
        named: dict[str, Argument | Definition | VariableGroup],
    ) -> list[Argument]:
        """What to pass to the host application for a `for_each_*` call."""
        if len(arguments) > 0 and len(named) > 0:
            raise TypeError(
                f"for_each_{operation} was given arguments both in order and by name "
                f"({', '.join(named)}). Give them all in order, or let the types of the "
                f"parameters of '{func.__name__}' say which variables they are."
            )
        if len(arguments) == 0:
            arguments = tuple(bind(operation, func, named))
        return [self._host_argument(argument) for argument in arguments]

    def _host_argument(self, argument: Argument | Definition | VariableGroup) -> Argument:
        """Replace a parameterization variable name with its host variable name, or with
        the variable itself if it is hook-scoped or mapped."""
        if isinstance(argument, VariableGroup):
            # Only a member with levels can be next to the place a function is applied to.
            members = tuple(
                self._beside(member.name, argument.side)
                if argument.side is not None and member.shape.is_level_resolved
                else self._variable(member.name)
                for member in argument.members
            )
            return Group(argument.name, members, argument.methods, argument.side)
        if isinstance(argument, str):
            return self._variable(argument)
        if isinstance(argument, Adjacent):
            return self._beside(argument.name, argument.side)
        if is_definition(argument):
            return self._variable(argument.name)
        return argument

    def _beside(
        self, name: str, side: Literal["above", "below", "upper", "lower"]
    ) -> Adjacent | HookScopedVariable | MappedVariable:
        """A variable at a location next to the one a function is applied to."""
        variable = self._variable(name)
        return Adjacent(variable, side) if isinstance(variable, str) else variable.at(side)

    def _variable(self, name: str) -> str | HookScopedVariable | MappedVariable:
        hook_scoped = self._hook_scoped.get(name)
        if hook_scoped is not None:
            return hook_scoped
        mapped = self._mapping.mapped.get(name)
        return self._mapping.host_name(name) if mapped is None else mapped
