# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Runs QUACS inside a host application that is not written in Python.

The host application calls the C functions declared in `embed/quacs_embed.h`. Those
functions start Python and pass every call on to an `EmbeddedRuntime`, which holds any
information about the simulation needed by QUACS.

The simulation is described by a Python configuration file that defines:

- `parameterizations`: a list of parameterization objects
- `hooks`: a `dict` that holds the names of the parameterizations to run for each hook label,
           in order.

The configuration can also define:

- `mapping`: a `dict` that says how the host application provides each variable that it does
             not hold under the name the parameterizations use. The value for a variable
             definition is the host application's name for the variable, or a `Mapped` that
             calculates the value from the host application's variables.
- `compiled`: `False` to run parameterization functions without Numba compilation.

The host application creates and owns every variable. It provides QUACS access to variable
memory by calling `bind_variable`. Host state data are operated on in-place.
"""

from __future__ import annotations

import runpy
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

from quacs.array_host import ArrayHostAdapter
from quacs.conformance import CellCheck, Check, ConformanceReport, tag_columns, verify
from quacs.exceptions import HostConfigError, UnknownVariableError
from quacs.hooks import HookDispatcher
from quacs.mapped import VariableMap
from quacs.mapping import variable_map
from quacs.parameterization import Parameterization
from quacs.registry import ParameterizationRegistry
from quacs.shapes import GridShape
from quacs.variables import HOST_SIZED, Permissions, VariableSpec


class Storage(IntEnum):
    """How the host application stores the values of a variable.

    The numbers match `quacs_storage` in `quacs_embed.h`.
    """

    FLOAT32 = 1
    FLOAT64 = 2
    INT32 = 3
    INT64 = 4
    BOOL = 5


_STORAGE_TYPES: dict[Storage, np.dtype[Any]] = {
    Storage.FLOAT32: np.dtype(np.float32),
    Storage.FLOAT64: np.dtype(np.float64),
    Storage.INT32: np.dtype(np.int32),
    Storage.INT64: np.dtype(np.int64),
    Storage.BOOL: np.dtype(np.bool_),
}

# Variable type identifiers. The `int` values match `quacs_shape`,
# `quacs_dtype`, and `quacs_permissions` in `quacs_embed.h`.
_SHAPE_CODES: dict[GridShape, int] = {
    GridShape.CELL: 1,
    GridShape.INTERFACE: 2,
    GridShape.SURFACE_CELL: 3,
    GridShape.MODEL_TOP_CELL: 4,
    GridShape.COLUMN: 5,
    GridShape.DOMAIN: 6,
}
_DTYPE_CODES: dict[str, int] = {"float": 1, "int": 2, "bool": 3}
_PERMISSION_CODES: dict[Permissions, int] = {
    Permissions.READ_ONLY: 1,
    Permissions.UPDATE: 2,
    Permissions.OWN: 3,
}


class _Memory:
    """Host memory description for use in creating Numpy wrappers."""

    def __init__(
        self, address: int, dtype: np.dtype[Any], shape: tuple[int, ...], strides: tuple[int, ...]
    ) -> None:
        self.__array_interface__ = {
            "version": 3,
            "data": (address, False),
            "typestr": dtype.str,
            "shape": shape,
            "strides": strides,
        }


class BoundHostAdapter(ArrayHostAdapter):
    """A host adapter for variables that stay in the memory of the host application."""

    def __init__(self, ncolumns: int, nlevels: int, compiled: bool = True) -> None:
        super().__init__(ncolumns, nlevels, compiled=compiled)
        self._arrays: dict[str, np.ndarray] = {}
        self._shapes: dict[str, GridShape] = {}

    def grid_shapes(self) -> dict[str, GridShape]:
        """Returns the shape of every variable that has been bound, by host name."""
        return self._shapes

    def view(self, host_name: str) -> np.ndarray:
        return self._arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        raise HostConfigError(
            f"Variable '{spec.name}' must be created by the host application and bound."
        )

    def bind(self, spec: VariableSpec, array: np.ndarray) -> None:
        """Uses `array` as the variable described by `spec`, replacing and previously
        associated array.

        Raises `ValueError` if the array does not have the variable's shape or type. The
        variable is then left without an associated array.
        """
        self._arrays[spec.name] = array
        self._shapes[spec.name] = spec.shape
        try:
            self._check(spec)
        except ValueError:
            del self._arrays[spec.name], self._shapes[spec.name]
            raise


class EmbeddedRuntime:
    """Everything QUACS knows about the current simulation in a host application.

    The host application uses instances of this class as follows, in order:

    1. Create an instance of `EmbeddedRuntime` with the configuration defining the
       parameterizations, hooks and which parameterizations to run in order, and
       optional QUACS settings including the `compiled` flag;
    2. `variables` to find out which variables to create, and which to look up;
    3. `set_grid` once the size of the grid is known;
    4. `bind_variable` for every variable used by any QUACS parameterization in
       configuration. Called once during initialization, and each time arrays
       change location in memory.
    5. `run_hook` for each QUACS hook embedded in the host application.
    """

    def __init__(self, config_path: str | Path) -> None:
        config = _load_config(str(config_path))
        self._parameterizations = {
            param.name: param for param_set in config.hooks.values() for param in param_set
        }.values()
        self._mapping = config.mapping
        self._compiled = config.compiled
        self._registry = ParameterizationRegistry()
        for parameterization in self._parameterizations:
            self._registry.register(parameterization)
        self._dispatcher = HookDispatcher(self._registry, config.hooks)
        self._variables: dict[str, VariableSpec] | None = None
        self._host: BoundHostAdapter | None = None
        self._started = False

    def variables(self) -> list[VariableSpec]:
        """Returns the variables used by the configured parameterizations, one for each
        host name.

        The host application must create each variable that has `OWN` permissions, and
        must already have every other one. After this, no more names can be mapped.

        Hook-scoped variables are excluded from the list. So are mapped variables: the
        variables they are calculated from are listed in their place.
        """
        if self._variables is None:
            self._variables = _merge(self._registry.collect_variable_specs(self._mapping))
        return list(self._variables.values())

    def variable_info(self, index: int) -> tuple[str, str, str, int, int, int, bool, int]:
        """Describes a variable in the form the C interface uses.

        The last entry is the size of the variable's extra dimension: 0 if it has none,
        or `HOST_SIZED` if the host application chooses the size.
        """
        spec = self.variables()[index]
        return (
            spec.name,
            spec.units,
            spec.description,
            _SHAPE_CODES[spec.shape],
            _DTYPE_CODES[spec.dtype],
            _PERMISSION_CODES[spec.permissions],
            spec.transported,
            spec.extra_dimension or 0,
        )

    def set_grid(self, ncolumns: int, nlevels: int) -> None:
        """Sets the number of columns and number of grid cells per column.

        This cannot change after being set.
        """
        if self._host is not None:
            raise HostConfigError("The grid has already been set.")
        if ncolumns < 1 or nlevels < 1:
            raise ValueError(f"A grid of {ncolumns} columns and {nlevels} levels has no cells.")
        self.variables()
        self._host = BoundHostAdapter(ncolumns, nlevels, self._compiled)

    def bind_variable(
        self,
        name: str,
        address: int,
        storage: int,
        column_stride: int = 0,
        level_stride: int = 0,
        extra_stride: int = 0,
        extra_size: int = 0,
    ) -> None:
        """Associates a host-owned in-memory array with a QUACS variable.

        `address` is where the value for the first column is, at the surface for variables
        that are per-grid-cell or per-interface.
        `column_stride` and `level_stride` are the distances in bytes from `address` to
        the next column and next level up, respectively. Either can be negative. `level_stride`
        is ignored for a variable without levels; both strides are ignored for variables with
        one value for the entire domain.

        For a variable with an extra dimension, `address` is where its first value is,
        `extra_stride` is the distance in bytes to the next value along the extra
        dimension, and `extra_size` is the number of values it has. Both are ignored for
        any other variable.

        A `bool` variable can be stored as integers that are 0 (false) or 1 (true).
        """
        host = self._grid()
        assert self._variables is not None
        spec = self._variables.get(name)
        if spec is None:
            raise UnknownVariableError(name, list(self._variables))
        if address == 0:
            raise ValueError(f"Variable '{name}' was bound to a null address.")
        if address < 0:
            raise ValueError(f"Invalid address for variable '{name}': {address}.")
        dtype = _STORAGE_TYPES[Storage(storage)]
        if spec.dtype == "bool" and dtype.kind == "i":
            # Only the byte that holds the 0 or 1 is used.
            if sys.byteorder == "big":
                address += dtype.itemsize - 1
            dtype = _STORAGE_TYPES[Storage.BOOL]
        shape = host.view_shape(spec.shape)
        strides: tuple[int, ...] = (column_stride, level_stride)[: len(shape)]
        if spec.extra_dimension is not None:
            if extra_size < 1:
                raise ValueError(
                    f"Variable '{name}' has an extra dimension, so `extra_size` must be at "
                    f"least 1, not {extra_size}."
                )
            shape, strides = (*shape, extra_size), (*strides, extra_stride)
        host.bind(spec, np.asarray(_Memory(address, dtype, shape, strides)))

    def run_hook(self, label: str) -> None:
        """Runs the parameterizations configured for hook `label`, in order."""
        host = self._grid()
        if not self._started:
            assert self._variables is not None
            if unbound := sorted(set(self._variables) - set(host.grid_shapes())):
                raise HostConfigError(f"These variables have not been bound: {', '.join(unbound)}")
            if any(isinstance(check, CellCheck) for check in self._parameterizations):
                tag_columns(self._view)
            self._started = True
        self._dispatcher.run(label, host, self._mapping)

    def check_conformance(self) -> ConformanceReport:
        """Reports on the conformance checks among the configured parameterizations."""
        checks = [check for check in self._parameterizations if isinstance(check, Check)]
        return verify(checks, self._view)

    def _grid(self) -> BoundHostAdapter:
        if self._host is None:
            raise HostConfigError("The grid has not been set.")
        return self._host

    def _view(self, name: str) -> np.ndarray:
        """Returns a variable by the name that the parameterizations use."""
        return self._grid().view(self._mapping.host_name(name))


@dataclass(frozen=True)
class _Config:
    """Configuration file definitions."""

    hooks: dict[str, list[Parameterization]]
    mapping: VariableMap
    compiled: bool


def _load_config(path: str) -> _Config:
    """Runs a QUACS configuration script and returns its parameterizations, hooks, and `compiled`.

    The folder of the file is added to the module search path, so that the file can
    import parameterizations that are kept alongside it.
    """
    folder = str(Path(path).resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    try:
        config = runpy.run_path(str(path))
    except Exception as error:
        raise HostConfigError(
            f"The configuration file '{path}' could not be run: {type(error).__name__}: {error}"
        ) from error
    missing = [name for name in ("hooks",) if name not in config]
    if missing:
        raise HostConfigError(
            f"The configuration file '{path}' does not define: {', '.join(missing)}."
        )
    if "names" in config and "mapping" not in config:
        raise HostConfigError(
            f"The configuration file '{path}' defines `names`, which is now called `mapping`."
        )
    try:
        mapping = variable_map(config.get("mapping"))
    except (TypeError, ValueError) as error:
        raise HostConfigError(f"In the configuration file '{path}': {error}") from error
    return _Config(
        dict(config["hooks"]),
        mapping,
        bool(config.get("compiled", True)),
    )


def _merge(specs: list[VariableSpec]) -> dict[str, VariableSpec]:
    """Combines the requests for each variable into one, keeping the strongest permissions."""
    strength = {Permissions.READ_ONLY: 0, Permissions.UPDATE: 1, Permissions.OWN: 2}
    merged: dict[str, VariableSpec] = {}
    for spec in specs:
        known = merged.get(spec.name)
        if known is None:
            merged[spec.name] = spec
            continue
        if (known.shape, known.dtype, known.extra_dimension) != (
            spec.shape,
            spec.dtype,
            spec.extra_dimension,
        ):
            raise ValueError(
                f"Variable '{spec.name}' is a {_kind(known)} for '{known.requested_by}' "
                f"but a {_kind(spec)} for '{spec.requested_by}'."
            )
        if strength[spec.permissions] > strength[known.permissions]:
            merged[spec.name] = spec
    return merged


def _kind(spec: VariableSpec) -> str:
    """Describes the shape and type of a variable, for an error message."""
    kind = f"{spec.shape.name} {spec.dtype}"
    if spec.extra_dimension == HOST_SIZED:
        return f"{kind} with an extra dimension sized by the host application"
    if spec.extra_dimension is not None:
        return f"{kind} with an extra dimension of {spec.extra_dimension}"
    return kind
