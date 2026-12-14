# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Hook-scoped variables: variables that QUACS keeps for the duration of one hook.

A hook-scoped variable allows parameterizations running within one hook to share gridded
data, without forcing the host application to save that data to its state. This is
intended for things like photolysis rate constants or emissions rates that are generated
by dedicated parameterizations and used by the chemistry solver, but are not needed
after the hook they are all part of finishes.

Hook-scoped variables are not available for output by the host application.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from quacs.shapes import GridShape
from quacs.variables import VariableSpec

# How QUACS stores each type of value
_STORAGE: dict[str, type[Any]] = {"float": np.float64, "int": np.int64, "bool": np.bool_}


@dataclass(frozen=True, eq=False)
class HookScopedVariable:
    """A hook-scoped variable, as a host adapter receives it in a `for_each_*` call.

    `name` is the name that the parameterizations use. The host application has no name
    for the variable.

    `array` holds the values in the standard layout of `ArrayHostAdapter.view`, with the
    columns in the order that the host adapter visits them:

    - one value per grid cell: shape `(columns, levels)`, with the surface first;
    - one value per interface: shape `(columns, levels + 1)`, with the surface first;
    - one value per column: shape `(columns,)`.

    A variable with an extra dimension has one more axis, last, with its size.

    `side` is as for `Adjacent`. It is `None` for a variable at the place the function
    is applied to.
    """

    name: str
    shape: GridShape
    array: np.ndarray
    side: Literal["above", "below", "upper", "lower"] | None = None

    def at(self, side: Literal["above", "below", "upper", "lower"]) -> HookScopedVariable:
        """Returns the variable at a location next to the one a function is applied to."""
        return HookScopedVariable(self.name, self.shape, self.array, side)


def _array_shape(spec: VariableSpec, ncolumns: int, nlevels: int) -> tuple[int, ...]:
    if spec.shape is GridShape.CELL:
        shape: tuple[int, ...] = (ncolumns, nlevels)
    elif spec.shape is GridShape.INTERFACE:
        shape = (ncolumns, nlevels + 1)
    else:
        shape = (ncolumns,)
    return shape if spec.extra_dimension is None else (*shape, spec.extra_dimension)


class HookScopedMemory:
    """The memory of the hook-scoped variables of a run.

    The memory of a variable is created the first time a hook uses it, and is used again
    by every later hook. It starts with values of zero or `False`.
    """

    def __init__(self) -> None:
        self._variables: dict[str, HookScopedVariable] = {}

    def start(
        self, specs: Iterable[VariableSpec], ncolumns: int, nlevels: int
    ) -> dict[str, HookScopedVariable]:
        """Returns the variables in `specs` for a hook that is about to run, by name.

        Every value is zero or `False`, so that nothing is carried over from an earlier
        hook, unless `clear_at_hook_start` is `False`.
        """
        started: dict[str, HookScopedVariable] = {}
        for spec in specs:
            shape = _array_shape(spec, ncolumns, nlevels)
            variable = self._variables.get(spec.name)
            if variable is None or variable.array.shape != shape:
                array = np.zeros(shape, dtype=_STORAGE[spec.dtype])
                variable = self._variables[spec.name] = HookScopedVariable(
                    spec.name, spec.shape, array
                )
            elif spec.clear_at_hook_start:
                variable.array[...] = 0
            started[spec.name] = variable
        return started
