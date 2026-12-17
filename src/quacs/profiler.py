# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""A simple profiler for parameterization developers.

`profile` runs one parameterization many times on a host, starting each run from
conditions determined by Latin hypercube sampling. It reports the mean per-grid-cell
runtime and standard deviation, and whether the parameterization functions can be
compiled by Numba.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numba
import numpy as np
from scipy.stats import qmc

from quacs.accessors import Adjacent, Argument, Scalar
from quacs.array_host import ArrayHostAdapter
from quacs.compiled import _group_class
from quacs.grouped import Group
from quacs.host_adapter import HostAdapter
from quacs.jit import compiled
from quacs.local import LocalVariable
from quacs.mapping import VariableMapping, variable_map
from quacs.parameterization import Parameterization
from quacs.registry import ParameterizationRegistry
from quacs.shapes import GridShape
from quacs.state import QuacsState
from quacs.variables import Permissions, VariableSpec, requested_variables

_ZEROS: dict[str, Scalar] = {"float": 0.0, "int": 0, "bool": False}

_Call = tuple[str, Callable[..., None], tuple[Argument, ...]]

_SCALAR_TYPES: dict[str, Any] = {"float": numba.float64, "int": numba.int64, "bool": numba.boolean}

# The QUACS data type of a local variable, by the kind of its NumPy data type
_LOCAL_DTYPES: dict[str, str] = {"f": "float", "i": "int", "u": "int", "b": "bool"}

# SimpleHost storage types
_STORAGE: dict[str, type] = {"float": np.float64, "int": np.int64, "bool": np.bool_}


class ProfilingHost(HostAdapter, Protocol):
    """A host application that will create and manage the state for the profiling run."""

    def create_variables(self, specs: list[VariableSpec]) -> None:
        """Creates every variable in `specs` that the host does not already have."""
        ...

    def grid_cell_count(self) -> int:
        """Returns the number of grid cells in the host's domain."""
        ...

    def domain_mean(self, host_name: str) -> float:
        """Returns the mean of a variable over the host's whole domain."""
        ...

    def fill(self, host_name: str, value: Scalar) -> None:
        """Sets a variable to `value` everywhere in the host's domain."""
        ...


class SimpleHost(ArrayHostAdapter):
    """A simple host adapater for profiling that creates each variable it is asked for."""

    def __init__(self, ncolumns: int, nlevels: int, compiled: bool) -> None:
        super().__init__(ncolumns, nlevels, compiled=compiled)
        self._arrays: dict[str, np.ndarray] = {}
        self._shapes: dict[str, GridShape] = {}

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self._shapes

    def view(self, host_name: str) -> np.ndarray:
        return self._arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        shape = self.view_shape(spec.shape, spec.extra_dimension)
        self._arrays[spec.name] = np.zeros(shape, _STORAGE[spec.dtype])
        self._shapes[spec.name] = spec.shape


@dataclass(frozen=True)
class FunctionReport:
    """Describes whether a function passed to a `for_each_*` operation can be compiled by Numba.

    `compiles` is `None` if the check could not be made.
    """

    name: str
    operation: str
    compiles: bool | None
    detail: str


@dataclass(frozen=True)
class ProfileReport:
    """The result of profiling one parameterization.


    `times` holds the runtime of each sample in seconds.
    `starting_values` holds the value each sampled variable started from in each sample.
    `ending_means` holds the domain mean of every variable the parameterization uses at
    the end of each sample.
    """

    parameterization: str
    grid_cells: int
    times: np.ndarray
    starting_values: dict[str, np.ndarray]
    ending_means: dict[str, np.ndarray]
    functions: list[FunctionReport]

    @property
    def cell_times(self) -> np.ndarray:
        """The run time of each sample per grid cell, in seconds."""
        return self.times / self.grid_cells

    @property
    def mean(self) -> float:
        return float(self.cell_times.mean())

    @property
    def standard_deviation(self) -> float:
        return float(self.cell_times.std(ddof=1))

    def __str__(self) -> str:
        statuses = {
            True: "compiles with Numba",
            False: "does not compile with Numba",
            None: "compilation status unknown",
        }
        cell_times = self.cell_times
        lines = [
            (
                f"Profile of '{self.parameterization}' over {len(self.times)} samples "
                f"on {self.grid_cells} grid cells. Times are per-grid-cell."
            ),
            f"  mean:                   {_format_time(self.mean)}",
            f"  standard deviation:     {_format_time(self.standard_deviation)}",
            f"  fastest sample:         {_format_time(float(cell_times.min()))}",
            f"  slowest sample:         {_format_time(float(cell_times.max()))}",
            "  variables, from lowest to highest across the samples:",
        ]
        rows = [["", "starting value", "ending domain mean"]]
        for name, means in self.ending_means.items():
            start = self.starting_values.get(name)
            rows.append(
                [name, "0" if start is None else _format_range(start), _format_range(means)]
            )
        widths = [max(len(row[column]) for row in rows) for column in range(3)]
        for row in rows:
            cells = [cell.ljust(width) for cell, width in zip(row, widths)]
            lines.append(("    " + "  ".join(cells)).rstrip())
        lines.append("  functions:")
        for function in self.functions:
            lines.append(
                f"    {function.name} (for_each_{function.operation}): "
                f"{statuses[function.compiles]}"
            )
            lines.extend(f"      {line}" for line in function.detail.splitlines())
        return "\n".join(lines)


def profile(
    parameterization: Parameterization,
    host: ProfilingHost,
    custom_ranges: dict[str, tuple[float, float]] | None = None,
    samples: int = 50,
    seed: int = 0,
    mapping: VariableMapping | None = None,
) -> ProfileReport:
    """Runs `parameterization` on `host` for `samples` different starting conditions and
    reports back timing and results.

    `custom_ranges` gives the expected range of each `float` or `int` variable, by the
    name the parameterization uses. A range is needed for every such variable the
    parameterization uses but does not own, unless the `range` attribute of the
    `VariableDefinition` is defined. A range provided in the `custom_ranges` dictionary
    overrides the `range` attribute of the `VariableDefinition` when both are present.

    `mapping` gives the host application's name for each variable that it holds under
    another name than the parameterization uses. A variable that the parameterization
    uses cannot be a `Mapped`, because the profiler sets the values that the
    parameterization starts from.

    The starting conditions are from a Latin hypercube sample. In each sample, the same
    value is applied to every grid cell/interface/column in the domain.
    """
    if samples < 2:
        raise ValueError("At least two samples are needed to calculate a standard deviation.")
    specs = {spec.name: spec for spec in requested_variables(parameterization)}
    ranges = {
        name: spec.definition.expected_range
        for name, spec in specs.items()
        if spec.definition is not None and spec.definition.expected_range is not None
    }
    ranges.update(custom_ranges or {})
    _check_ranges(parameterization.name, specs, ranges)

    registry = ParameterizationRegistry()
    registry.register(parameterization)
    name_map = variable_map(mapping)
    if mapped := sorted(name for name in specs if name in name_map.mapped):
        raise ValueError(
            f"'{parameterization.name}' cannot be profiled with a `mapping` that calculates "
            f"variables it uses: {', '.join(mapped)}. Profile it without them."
        )
    # A parameterization is profiled on its own and not in a hook, so its hook-scoped
    # variables are kept in the host like the others.
    host_specs = [
        *registry.collect_variable_specs(name_map),
        *registry.collect_variable_specs(name_map, hook_scoped=True),
    ]
    host.create_variables(host_specs)

    state = QuacsState(host, name_map)
    grid_cells = host.grid_cell_count()
    sampled = [spec for spec in specs.values() if _is_sampled(spec, ranges)]
    starting_values = _sample(sampled, ranges, samples, np.random.default_rng(seed))

    host_names = {name: name_map.host_name(name) for name in specs}

    def start_from(sample: int) -> None:
        for name, spec in specs.items():
            if name in starting_values:
                host.fill(host_names[name], starting_values[spec.name][sample].item())
            else:
                host.fill(host_names[name], _ZEROS[spec.dtype])

    # An untimed first run records the functions the parameterization uses, and gives a
    # host that compiles them the chance to do so.
    recorder = _RecordingHost(host)
    start_from(0)
    parameterization.run(QuacsState(recorder, name_map))

    times = np.empty(samples)
    ending_means = {name: np.empty(samples) for name in specs}
    for sample in range(samples):
        start_from(sample)
        start = time.perf_counter()
        parameterization.run(state)
        times[sample] = time.perf_counter() - start
        for name, host_name in host_names.items():
            ending_means[name][sample] = host.domain_mean(host_name)

    variables = {spec.name: spec for spec in host_specs}
    functions = _check_functions(recorder.calls, variables)
    return ProfileReport(
        parameterization.name, grid_cells, times, starting_values, ending_means, functions
    )


def _is_sampled(spec: VariableSpec, ranges: dict[str, tuple[float, float]]) -> bool:
    if spec.dtype == "bool":
        return spec.permissions is not Permissions.OWN
    return spec.name in ranges


def _check_ranges(
    parameterization: str, specs: dict[str, VariableSpec], ranges: dict[str, tuple[float, float]]
) -> None:
    unknown = sorted(name for name in ranges if name not in specs)
    if unknown:
        raise ValueError(
            f"Ranges were given for variables that '{parameterization}' does not use: "
            f"{', '.join(unknown)}"
        )
    booleans = sorted(name for name in ranges if specs[name].dtype == "bool")
    if booleans:
        raise ValueError(f"Ranges cannot be given for bool variables: {', '.join(booleans)}")
    missing = sorted(
        name
        for name, spec in specs.items()
        if spec.permissions is not Permissions.OWN and not _is_sampled(spec, ranges)
    )
    if missing:
        raise ValueError(
            f"A range is needed for every variable '{parameterization}' does not own. "
            f"Missing: {', '.join(missing)}"
        )


def _bounds(spec: VariableSpec, ranges: dict[str, tuple[float, float]]) -> tuple[float, float]:
    """The interval to sample for a variable.

    Integers are sampled from `[low, high + 1)` and rounded down, so that every integer
    in the range is equally likely to be sampled. Booleans are sampled from `[0, 1)`.
    """
    if spec.dtype == "bool":
        return (0.0, 1.0)
    low, high = ranges[spec.name]
    return (low, high + 1) if spec.dtype == "int" else (low, high)


def _sample(
    sampled: list[VariableSpec],
    ranges: dict[str, tuple[float, float]],
    samples: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Draw a Latin hypercube sample.

    Each variable's range is split into `samples` equal bins, and every bin is used
    exactly once.
    """
    if not sampled:
        return {}
    lower, upper = zip(*(_bounds(spec, ranges) for spec in sampled))
    unit = qmc.LatinHypercube(d=len(sampled), rng=rng).random(n=samples)
    scaled = qmc.scale(unit, lower, upper)
    points: dict[str, np.ndarray] = {}
    for column, spec in enumerate(sampled):
        values = scaled[:, column]
        if spec.dtype == "bool":
            points[spec.name] = values < 0.5
        elif spec.dtype == "int":
            points[spec.name] = np.minimum(np.floor(values), upper[column] - 1).astype(int)
        else:
            points[spec.name] = values
    return points


class _RecordingHost:
    """Passes every operation on to a host, and records the functions it was given."""

    def __init__(self, host: HostAdapter) -> None:
        self._host = host
        self.calls: list[_Call] = []

    @property
    def ncolumns(self) -> int:
        return self._host.ncolumns

    @property
    def nlevels(self) -> int:
        return self._host.nlevels

    def for_each_cell(self, func: Callable[..., None], *arguments: Argument) -> None:
        self.calls.append(("cell", func, arguments))
        self._host.for_each_cell(func, *arguments)

    def for_each_column(
        self,
        func: Callable[..., None],
        *arguments: Argument,
        start: Literal["surface", "model_top"] = "surface",
    ) -> None:
        self.calls.append(("column", func, arguments))
        self._host.for_each_column(func, *arguments, start=start)

    def for_each_interface(self, func: Callable[..., None], *arguments: Argument) -> None:
        self.calls.append(("interface", func, arguments))
        self._host.for_each_interface(func, *arguments)


def _name(argument: Argument) -> str:
    return (
        argument.name
        if isinstance(argument, Adjacent)
        else argument
        if isinstance(argument, str)
        else "local scalar"
    )


def _side(argument: Argument) -> str | None:
    return argument.side if isinstance(argument, (Adjacent, Group)) else None


def _argument_type(
    argument: Argument, variables: dict[str, VariableSpec], accessors: dict[tuple[str, bool], Any]
) -> Any:
    """The Numba type a function receives for one entry in a `for_each_*` call."""
    if isinstance(argument, LocalVariable):
        return accessors[_LOCAL_DTYPES[argument.dtype.kind], False]
    if isinstance(argument, Group):
        members = [_argument_type(member, variables, accessors) for member in argument.members]
        cls = _group_class(argument.methods, len(members))
        fields = [numba.types.Tuple(members), numba.types.int64, numba.types.int64]  # type: ignore[no-untyped-call]
        return numba.types.NamedTuple(fields, cls)  # type: ignore[no-untyped-call]
    if not isinstance(argument, (str, Adjacent)):
        return numba.typeof(argument)  # type: ignore[no-untyped-call]
    spec = variables[_name(argument)]
    if spec.shape is GridShape.DOMAIN:
        return _SCALAR_TYPES[spec.dtype]
    return accessors[spec.dtype, spec.extra_dimension is not None]


def _check_functions(
    calls: list[_Call], variables: dict[str, VariableSpec]
) -> list[FunctionReport]:
    """Try to compile each recorded function with Numba, without running it."""
    accessors, column = _stand_in_types()
    reports = []
    for operation, func, arguments in calls:
        present = [_argument_type(argument, variables, accessors) for argument in arguments]
        variants = [present]
        for side in ("above", "below"):
            if any(_side(argument) == side for argument in arguments):
                variants.append(
                    [
                        numba.types.none if _side(argument) == side else argument_type
                        for argument, argument_type in zip(arguments, present)
                    ]
                )
        leading = [column] if operation == "column" else []
        try:
            dispatcher = compiled(func)
            for variant in variants:
                dispatcher.compile(tuple(leading + variant))
        except Exception as error:  # noqa: BLE001
            reports.append(FunctionReport(func.__name__, operation, False, str(error)))
        else:
            reports.append(FunctionReport(func.__name__, operation, True, ""))
    return reports


def _stand_in_types() -> tuple[dict[tuple[str, bool], Any], Any]:
    """Numba types that stand in for a host's accessors and column.

    The accessors are by the type of the variable's values and whether the variable has
    an extra dimension. They are only used to check that a function compiles. They are
    never run.
    """
    from numba import boolean, float64, int64
    from numba.experimental import jitclass  # type: ignore[attr-defined]

    def accessor(value_type: Any) -> Any:
        @jitclass([("value", value_type)])
        class AccessorStandIn:
            def __init__(self, value) -> None:  # type: ignore[no-untyped-def]
                self.value = value

            def get(self):  # type: ignore[no-untyped-def]
                return self.value

            def set(self, value):  # type: ignore[no-untyped-def]
                self.value = value

        return AccessorStandIn.class_type.instance_type  # type: ignore[attr-defined]

    def indexed_accessor(value_type: Any) -> Any:
        @jitclass([("value", value_type)])
        class IndexedAccessorStandIn:
            def __init__(self, value) -> None:  # type: ignore[no-untyped-def]
                self.value = value

            def get(self, index):  # type: ignore[no-untyped-def]
                return self.value

            def set(self, value, index):  # type: ignore[no-untyped-def]
                self.value = value

            def size(self):  # type: ignore[no-untyped-def]
                return 1

        return IndexedAccessorStandIn.class_type.instance_type  # type: ignore[attr-defined]

    @jitclass([("level", int64)])
    class ColumnStandIn:
        def __init__(self) -> None:
            self.level = 0

        def step_toward_surface(self, count: int = 1) -> None:
            self.level += count

        def step_toward_model_top(self, count: int = 1) -> None:
            self.level -= count

        def select_surface_cell(self) -> None:
            self.level = 0

        def select_model_top(self) -> None:
            self.level = 0

        def at_surface(self, buffer: int = 0) -> int:
            return self.level <= buffer

        def at_model_top(self, buffer: int = 0) -> int:
            return self.level <= buffer

    value_types = {"float": float64, "int": int64, "bool": boolean}
    accessors = {
        (dtype, indexed): (indexed_accessor if indexed else accessor)(value_type)
        for dtype, value_type in value_types.items()
        for indexed in (False, True)
    }
    return accessors, ColumnStandIn.class_type.instance_type  # type: ignore[attr-defined]


def _format_time(seconds: float) -> str:
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6)):
        if seconds >= scale:
            return f"{seconds / scale:.3f} {unit}"
    return f"{seconds / 1e-9:.0f} ns"


def _format_range(values: np.ndarray) -> str:
    return f"{float(values.min()):.4g} to {float(values.max()):.4g}"
