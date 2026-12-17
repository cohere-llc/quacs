# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Rules for `for_each_*` operations.

`resolve` determines what each entry in a `for_each_*` call refers to, The rules depend
only on the shape of each variable, so any host adapter can apply them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from quacs.accessors import Adjacent, Argument, Scalar
from quacs.exceptions import UnknownVariableError
from quacs.grouped import Group
from quacs.hook_scoped import HookScopedVariable
from quacs.local import LocalVariable
from quacs.mapped import INPUT_SIDES, Input, MappedVariable
from quacs.shapes import GridShape

type Operation = Literal["cell", "column", "interface"]

# Allowed directional decorators for each GridShape
_SELECTORS: dict[tuple[str, GridShape], tuple[str | None, ...]] = {
    ("cell", GridShape.CELL): (None,),
    ("cell", GridShape.INTERFACE): ("upper", "lower"),
    ("column", GridShape.CELL): (None,),
    ("column", GridShape.INTERFACE): ("upper", "lower"),
    ("interface", GridShape.CELL): ("above", "below"),
    ("interface", GridShape.INTERFACE): (None,),
}

# Array index of a variable relative to the selected grid cell or interface.
_LEVEL_OFFSETS: dict[str | None, int] = {None: 0, "upper": 1, "lower": 0, "above": 0, "below": -1}

# Shapes that are settable for `for_each_cell` and `for_each_interface` functions.
# `for_each_column` can set both cell and interface variables.
_SETTABLE: dict[str, GridShape] = {"cell": GridShape.CELL, "interface": GridShape.INTERFACE}

READ_ONLY_REASONS: dict[str, str] = {
    "cell": (
        "this function is applied to every grid cell, where only variables with one value "
        "per grid cell can be set. Use for_each_column to set this variable."
    ),
    "interface": (
        "this function is applied to every interface, where only variables with one value "
        "per interface can be set. Use for_each_column to set this variable."
    ),
}


@dataclass(frozen=True)
class Slot:
    """Describes what a variable name passed to a `for_each_*` operation refers to.

    `level_offset` is the variable's array index relative to the selected grid cell
    or interface. Arrays are indexed starting at the surface. Interface `k` is the lower
    interface of grid cell `k`. `level_offset` is None for variables without levels.

    `read_only` is `True` if the function is not allowed to set the variable.

    `array` holds the values of a hook-scoped variable, in the standard layout of
    `ArrayHostAdapter.view`. It is `None` for a variable of the host application.

    `index` selects one value of a variable with an extra dimension, for a mapped
    variable that is calculated from that value.
    """

    name: str
    shape: GridShape
    level_offset: int | None
    read_only: bool
    array: np.ndarray | None = field(default=None, compare=False)
    index: int | None = None


@dataclass(frozen=True)
class MappedSlot:
    """Describes what a mapped variable passed to a `for_each_*` operation refers to.

    `name`, `shape`, `level_offset`, and `read_only` are as for `Slot`, for the variable
    that the function receives. `read`, `write`, and `inputs` are as for
    `MappedVariable`, with each variable among the inputs resolved for the place the
    mapped variable is at. `target` is the variable that a value is stored in.
    """

    name: str
    shape: GridShape
    level_offset: int | None
    read_only: bool
    read: Callable[..., Any] = field(compare=False)
    write: Callable[..., Any] | None = field(compare=False)
    inputs: tuple[Slot | MappedSlot | Scalar, ...]
    target: Slot | None


@dataclass(frozen=True)
class GroupSlot:
    """Describes what a group of variables passed to a `for_each_*` operation refers to.

    `name` and `methods` are as for `Group`. `members` has what each member refers to.
    """

    name: str
    members: tuple[Slot | MappedSlot, ...]
    methods: Mapping[str, Callable[..., Any]] = field(compare=False)


@dataclass(frozen=True, eq=False)
class Field:
    """Describes a variable that will be used in a `for_each_*` run.

    `array` has one row per column. For a variable with levels, each row holds the
    levels index starting at the surface and increasing with altitude. For any other
    variable, each row holds one value. A variable with an extra dimension has a third
    axis for it. `level_offset` and `read_only` are as for `Slot`.
    """

    name: str
    array: np.ndarray
    level_offset: int | None
    read_only: bool

    def exists_at(self, level: int) -> bool:
        """Whether the variable has a value where it is, for a selected level."""
        if self.level_offset is None:
            return True
        return bool(0 <= level + self.level_offset < self.array.shape[1])


@dataclass(frozen=True, eq=False)
class MappedField:
    """Describes a mapped variable that will be used in a `for_each_*` run.

    `read`, `write`, and `inputs` are as for `MappedVariable`, with a `Field` for each
    variable among the inputs. `target` is the variable that a value is stored in.

    `level_offset` and `read_only` are as for `Slot`, for the mapped variable itself.
    `levels` is the number of levels the mapped variable has, or `None` if it has none.
    """

    name: str
    read: Callable[..., Any]
    write: Callable[..., Any] | None
    inputs: tuple[Field | MappedField | Scalar, ...]
    target: Field | None
    level_offset: int | None
    levels: int | None
    read_only: bool

    def exists_at(self, level: int) -> bool:
        """Whether the variable has a value where it is, for a selected level."""
        if self.level_offset is None or self.levels is None:
            return True
        return 0 <= level + self.level_offset < self.levels


@dataclass(frozen=True, eq=False)
class GroupField:
    """Describes a group of variables that will be used in a `for_each_*` run.

    `name` and `methods` are as for `Group`. `members` has a `Field` or a `MappedField`
    for each member, or the value of a member with one value for the whole domain.
    """

    name: str
    members: tuple[Field | MappedField | Scalar, ...]
    methods: Mapping[str, Callable[..., Any]]

    def exists_at(self, level: int) -> bool:
        """Whether every member has a value where it is, for a selected level."""
        return all(
            member.exists_at(level)
            for member in self.members
            if isinstance(member, (Field, MappedField))
        )


# Type for each argument in a `for_each_*` call.
type Operand = Field | MappedField | GroupField | Scalar | LocalVariable


def check_local(local: LocalVariable, nlevels: int) -> None:
    """Checks that a function cannot reach outside of a local variable's memory."""
    if local.nlevels < nlevels:
        raise ValueError(
            f"A local variable has room for {local.nlevels} vertical levels, but a "
            f"column has {nlevels}."
        )


def resolve(
    operation: Operation,
    arguments: tuple[Argument, ...],
    shapes: Mapping[str, GridShape],
) -> list[Slot | MappedSlot | GroupSlot | Scalar | LocalVariable]:
    """Determines what each entry in a `for_each_*` call refers to."

    `shapes` gives the shape of every variable in the host state, by host name.
    Primitive types and local variables are returned unchanged; each variable is
    returned as a `Slot`. The `Slot` of a hook-scoped variable has a view of its values.
    A mapped variable is returned as a `MappedSlot`, and a group of variables as a
    `GroupSlot`.

    Raises `UnknownVariableError` for a name that is not in `shapes`, and `ValueError`
    for a variable that is named with the wrong directional selector for the operation,
    or a local variable in an operation that cannot use one.
    """
    settable = _SETTABLE.get(operation)
    resolved: list[Slot | MappedSlot | GroupSlot | Scalar | LocalVariable] = []
    for argument in arguments:
        array: np.ndarray | None = None
        side: str | None
        if isinstance(argument, Group):
            members = tuple(
                member
                for member in resolve(operation, argument.members, shapes)
                if isinstance(member, (Slot, MappedSlot))
            )
            resolved.append(GroupSlot(argument.name, members, argument.methods))
            continue
        if isinstance(argument, MappedVariable):
            _check_side(operation, argument.name, argument.shape, argument.side)
            resolved.append(_mapped_slot(operation, argument, _offset(argument), shapes))
            continue
        if isinstance(argument, HookScopedVariable):
            name, side, array = argument.name, argument.side, argument.array
        elif isinstance(argument, Adjacent):
            name, side = argument.name, argument.side
        elif isinstance(argument, str):
            name, side = argument, None
        elif isinstance(argument, (float, int, bool)):
            resolved.append(argument)
            continue
        elif isinstance(argument, LocalVariable):
            if operation != "column":
                raise ValueError(
                    f"A local variable cannot be passed to for_each_{operation}. "
                    f"Use for_each_column instead."
                )
            resolved.append(argument)
            continue
        else:
            raise TypeError(
                f"for_each_{operation} arguments must be variable names, groups of "
                f"variables, local variables, floats, ints, or bools, not "
                f"{type(argument).__name__}."
            )
        if isinstance(argument, HookScopedVariable):
            shape = argument.shape
        elif name not in shapes:
            raise UnknownVariableError(name, list(shapes))
        else:
            shape = shapes[name]
        _check_side(operation, name, shape, side)
        resolved.append(
            Slot(
                name,
                shape,
                _LEVEL_OFFSETS[side] if shape.is_level_resolved else None,
                read_only=shape is GridShape.DOMAIN
                or (settable is not None and shape is not settable),
                array=array,
            )
        )
    return resolved


def _check_side(operation: Operation, name: str, shape: GridShape, side: str | None) -> None:
    """Checks that a variable is named with the directional selector the operation needs."""
    allowed = _SELECTORS.get((operation, shape), (None,))
    if side not in allowed:
        expected = " or ".join(f"{s}()" for s in allowed if s) or "no selector"
        raise ValueError(
            f"In for_each_{operation}, the {shape.name} variable '{name}' must be "
            f"passed with {expected}."
        )


def _offset(variable: MappedVariable) -> int | None:
    return _LEVEL_OFFSETS[variable.side] if variable.shape.is_level_resolved else None


def _mapped_slot(
    operation: Operation,
    variable: MappedVariable,
    level_offset: int | None,
    shapes: Mapping[str, GridShape],
) -> MappedSlot:
    """Resolves a mapped variable that is at `level_offset` from the selected grid cell
    or interface, and each variable it is calculated from."""

    def shape_of(name: str) -> GridShape:
        if name not in shapes:
            raise UnknownVariableError(name, list(shapes))
        return shapes[name]

    def offset_of(name: str, shape: GridShape, side: str | None) -> int | None:
        if not shape.is_level_resolved:
            return None
        if level_offset is None or side not in INPUT_SIDES.get((variable.shape, shape), ()):
            raise ValueError(
                f"The mapped variable '{variable.name}' is a {variable.shape.name} variable, "
                f"and cannot be calculated from the {shape.name} variable '{name}' the way "
                f"its mapping says."
            )
        return level_offset + _LEVEL_OFFSETS[side]

    inputs: list[Slot | MappedSlot | Scalar] = []
    for given in variable.inputs:
        if isinstance(given, MappedVariable):
            inputs.append(
                _mapped_slot(
                    operation, given, offset_of(given.name, given.shape, given.side), shapes
                )
            )
        elif isinstance(given, Input):
            shape = shape_of(given.name)
            inputs.append(
                Slot(
                    given.name,
                    shape,
                    offset_of(given.name, shape, given.side),
                    read_only=True,
                    index=given.index,
                )
            )
        else:
            inputs.append(given)
    settable = _SETTABLE.get(operation)
    read_only = variable.shape is GridShape.DOMAIN or (
        settable is not None and variable.shape is not settable
    )
    target = None
    if variable.target is not None:
        shape = shape_of(variable.target)
        target = Slot(variable.target, shape, offset_of(variable.target, shape, None), read_only)
    return MappedSlot(
        variable.name,
        variable.shape,
        level_offset,
        read_only or variable.write is None,
        variable.read,
        variable.write,
        tuple(inputs),
        target,
    )
