# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""A reusable host adapter for host applications that can present variables as NumPy views.

Hosts that are unable to use this adapter can implement the `HostAdapter` protocol directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np

from quacs.accessors import Argument, Scalar
from quacs.compiled import CompiledEngine
from quacs.exceptions import OverwriteVariableError, VariableNotFoundError
from quacs.interpreted import InterpretedEngine
from quacs.operations import (
    Field,
    GroupField,
    GroupSlot,
    MappedField,
    MappedSlot,
    Operand,
    Operation,
    Slot,
    resolve,
)
from quacs.shapes import GridShape
from quacs.variables import HOST_SIZED, Permissions, VariableSpec

# The kinds of NumPy data types that can store each QUACS data type
_KINDS: dict[str, str] = {"float": "f", "int": "iu", "bool": "b"}


class ArrayHostAdapter(ABC):
    """A host adapter for host application that can present each variable as a NumPy view.

    A host application subclasses this and provides `grid_shapes`, `view`, and
    `create_variable`. This class provides the `for_each_*` operations, the registration
    of variables, and what the QUACS profiler needs.

    `view` must return each variable in standard layout, without copying it:

    - one value per grid cell: shape `(columns, levels)`, with the surface first;
    - one value per interface: shape `(columns, levels + 1)`, with the surface first;
    - one value per column: shape `(columns,)`;
    - one value for the whole domain: one element.

    A variable with an extra dimension has one more axis, last, with the size of the
    extra dimension: `(columns, levels, size)` or `(columns, size)`, for example.

    With `compiled=True`, parameterization functions are compiled with Numba. Otherwise
    they are called from a Python loop.
    """

    def __init__(self, ncolumns: int, nlevels: int, compiled: bool = True) -> None:
        self._ncolumns = ncolumns
        self._nlevels = nlevels
        self._engine: InterpretedEngine | CompiledEngine = (
            CompiledEngine(ncolumns, nlevels) if compiled else InterpretedEngine(ncolumns, nlevels)
        )

    @property
    def ncolumns(self) -> int:
        return self._ncolumns

    @property
    def nlevels(self) -> int:
        return self._nlevels

    # Host Application provided functions

    @abstractmethod
    def grid_shapes(self) -> Mapping[str, GridShape]:
        """Returns the shape of every variable in the host application state, by host name."""

    @abstractmethod
    def view(self, host_name: str) -> np.ndarray:
        """Returns a view of a variable in the standard layout, without copying it."""

    @abstractmethod
    def create_variable(self, spec: VariableSpec) -> None:
        """Creates a variable the host application does not have, set to zero or `False`.

        `spec.name` is the host name. Afterwards the variable must be in `grid_shapes`
        and available from `view`, with the shape that
        `view_shape(spec.shape, spec.extra_dimension)` returns.
        """

    # General-use functions

    def view_shape(self, shape: GridShape, extra_dimension: int | None = None) -> tuple[int, ...]:
        """Returns the array shape of the standard layout for a variable shape.

        A variable with an extra dimension has a last axis of that size. The size is
        `HOST_SIZED` when the host application decides it.
        """
        if shape is GridShape.CELL:
            base: tuple[int, ...] = (self._ncolumns, self._nlevels)
        elif shape is GridShape.INTERFACE:
            base = (self._ncolumns, self._nlevels + 1)
        elif shape is GridShape.DOMAIN:
            base = ()
        else:
            base = (self._ncolumns,)
        return base if extra_dimension is None else (*base, extra_dimension)

    # The grid-iterating operations

    def for_each_cell(self, func: Callable[..., None], *arguments: Argument) -> None:
        self._engine.run("cell", func, self._fields("cell", arguments))

    def for_each_column(
        self,
        func: Callable[..., None],
        *arguments: Argument,
        start: Literal["surface", "model_top"] = "surface",
    ) -> None:
        start_level = 0 if start == "surface" else self._nlevels - 1
        self._engine.run("column", func, self._fields("column", arguments), start_level)

    def for_each_interface(self, func: Callable[..., None], *arguments: Argument) -> None:
        self._engine.run("interface", func, self._fields("interface", arguments))

    # Variable registration

    def allocate_registered_variables(self, specs: list[VariableSpec]) -> None:
        """Creates the variables that parameterizations own and checks that the rest exist.

        `specs` is the list returned by `Runtime.register_variables`.
        """
        for spec in specs:
            if spec.permissions is Permissions.OWN:
                if spec.name in self.grid_shapes():
                    raise OverwriteVariableError(
                        spec.name, ["host application", spec.requested_by or "unknown"]
                    )
                self.create_variable(spec)
        for spec in specs:
            self._check(spec)

    # Functions used only by the profiler

    def create_variables(self, specs: list[VariableSpec]) -> None:
        """Creates every variable in `specs` that the host application does not have.

        A variable with an extra dimension that the host application sizes is not
        created, because there is no size to give it. The host application must have it.
        """
        for spec in specs:
            if spec.name not in self.grid_shapes() and spec.extra_dimension != HOST_SIZED:
                self.create_variable(spec)
            self._check(spec)

    def grid_cell_count(self) -> int:
        return self._ncolumns * self._nlevels

    def domain_mean(self, host_name: str) -> float:
        return float(self.view(host_name).mean())

    def fill(self, host_name: str, value: Scalar) -> None:
        self.view(host_name)[...] = value

    def _fields(self, operation: Operation, arguments: tuple[Argument, ...]) -> list[Operand]:
        """Attach storage to each variable named in a  `for_each_*` call."""
        fields: list[Operand] = []
        for argument in resolve(operation, arguments, self.grid_shapes()):
            if isinstance(argument, GroupSlot):
                members = tuple(self._field(member) for member in argument.members)
                fields.append(GroupField(argument.name, members, argument.methods))
            elif isinstance(argument, (Slot, MappedSlot)):
                fields.append(self._field(argument))
            else:
                fields.append(argument)
        return fields

    def _field(self, slot: Slot | MappedSlot) -> Field | MappedField | Scalar:
        """Attach storage to a variable. A variable with one value for the whole domain
        is returned as its value."""
        if isinstance(slot, MappedSlot):
            inputs = tuple(
                self._field(given) if isinstance(given, (Slot, MappedSlot)) else given
                for given in slot.inputs
            )
            if slot.shape is GridShape.DOMAIN:
                value: Scalar = slot.read(*inputs)
                return value
            target = None
            if slot.target is not None:
                stored = self._field(slot.target)
                assert isinstance(stored, Field)
                target = stored
            levels = None
            if slot.shape.is_level_resolved:
                levels = self.view_shape(slot.shape)[1]
            return MappedField(
                slot.name,
                slot.read,
                slot.write,
                inputs,
                target,
                slot.level_offset,
                levels,
                slot.read_only,
            )
        if slot.shape is GridShape.DOMAIN:
            item: Scalar = self.view(slot.name).item()
            return item
        # slot.array is not None for hook-scoped variables
        array = self.view(slot.name) if slot.array is None else slot.array
        if slot.index is not None:
            if array.ndim != len(self.view_shape(slot.shape)) + 1:
                raise ValueError(
                    f"A mapped variable uses an element of variable '{slot.name}', which "
                    f"has no extra dimension."
                )
            if slot.index >= array.shape[-1]:
                raise IndexError(
                    f"A mapped variable uses element {slot.index} of variable "
                    f"'{slot.name}', which has {array.shape[-1]} values in its extra "
                    f"dimension."
                )
            array = array[..., slot.index]
        if slot.level_offset is None:
            array = array[:, np.newaxis]
        return Field(slot.name, array, slot.level_offset, slot.read_only)

    def _check(self, spec: VariableSpec) -> None:
        """Check that the host application has a variable that matches `spec`."""
        shapes = self.grid_shapes()
        if spec.name not in shapes:
            raise VariableNotFoundError(spec.name, spec.requested_by or "unknown")
        if shapes[spec.name] is not spec.shape:
            raise ValueError(
                f"Variable '{spec.name}' is {shapes[spec.name].name} in the host application "
                f"but was requested as {spec.shape.name}"
            )
        array = self.view(spec.name)
        if array.dtype.kind not in _KINDS[spec.dtype]:
            raise ValueError(
                f"Variable '{spec.name}' is stored as {array.dtype} in the host application "
                f"but was requested as {spec.dtype}."
            )
        if spec.shape is GridShape.DOMAIN:
            if array.size != 1:
                raise ValueError(
                    f"The view of variable '{spec.name}' has {array.size} elements, but a "
                    f"DOMAIN variable should have one."
                )
        else:
            expected = self.view_shape(spec.shape, spec.extra_dimension)
            if not _fits(array.shape, expected):
                needed = f"{expected}"
                if expected[-1] == HOST_SIZED:
                    needed = f"{expected[:-1]} with one more axis, of any size"
                raise ValueError(
                    f"The view of variable '{spec.name}' has shape {array.shape}, but a "
                    f"{spec.shape.name} variable needs shape {needed}"
                )


def _fits(actual: tuple[int, ...], expected: tuple[int, ...]) -> bool:
    """Whether a view has the expected shape. A last axis of `HOST_SIZED` fits any size."""
    if expected and expected[-1] == HOST_SIZED:
        return len(actual) == len(expected) and actual[:-1] == expected[:-1] and actual[-1] > 0
    return actual == expected
