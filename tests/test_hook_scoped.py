# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of hook-scoped variables: variables that QUACS keeps for the duration of a hook."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from quacs import (
    Parameterization,
    PerCell,
    PerColumn,
    PerDomain,
    PerInterface,
    QuacsState,
    Runtime,
    VariableSpec,
    attach_variables,
    define,
)
from quacs.accessors import Above, Below, Column, Lower, Upper, Variable, upper
from quacs.array_host import ArrayHostAdapter
from quacs.embed import EmbeddedRuntime, Storage
from quacs.exceptions import (
    HookScopeError,
    OverwriteVariableError,
    ReadOnlyVariableError,
    UnknownVariableError,
)
from quacs.hook_scoped import HookScopedMemory
from quacs.profiler import profile
from quacs.shapes import GridShape
from quacs.variables import Permissions

NCOLUMNS = 3
NLEVELS = 4

_STORAGE = {"float": np.float64, "int": np.int32, "bool": np.bool_}


class source(PerCell[float]):
    """A variable that the host application has, under another name"""

    units = "1"


class result(PerCell[float]):
    units = "1"


class gaps(PerInterface[int]):
    units = "1"


class doubled(PerCell[float]):
    units = "1"
    hook_scoped = True


class level(PerCell[int]):
    units = "1"
    hook_scoped = True


class edge(PerInterface[float]):
    units = "1"
    hook_scoped = True


class is_odd(PerColumn[bool]):
    units = "1"
    hook_scoped = True


class kept(PerCell[float]):
    """A hook-scoped variable that is not cleared when a hook starts"""

    units = "1"
    hook_scoped = True
    clear_at_hook_start = False


NAMES = {source: "host_source"}


class Host(ArrayHostAdapter):
    """A host with one variable of its own, which keeps the names of the variables it is
    asked to create."""

    def __init__(self, compiled: bool = False) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        cells = (NCOLUMNS, NLEVELS)
        self.arrays: dict[str, np.ndarray] = {
            "host_source": np.linspace(0.1, 1.2, NCOLUMNS * NLEVELS).reshape(cells)
        }
        self.shapes: dict[str, GridShape] = {"host_source": GridShape.CELL}
        self.created: list[str] = []

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self.shapes

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        self.created.append(spec.name)
        self.arrays[spec.name] = np.zeros(self.view_shape(spec.shape), _STORAGE[spec.dtype])
        self.shapes[spec.name] = spec.shape


@attach_variables(
    [source.read_only(), doubled.own(), level.own(), edge.own(), is_odd.own()],
)
class Producer:
    """Sets a hook-scoped variable of each kind. With `once`, only on its first run."""

    def __init__(self, name: str = "producer", once: bool = False) -> None:
        self.name = name
        self.runs = 0
        self._once = once

    def run(self, state: QuacsState) -> None:
        def produce(
            column: Column,
            value: source,
            twice: doubled,
            number: level,
            above: Upper[edge],
            below: Lower[edge],
            odd: is_odd,
        ) -> None:
            count = 1
            while True:
                twice.set(2.0 * value.get())
                number.set(count)
                below.set(count - 0.5)
                if column.at_model_top():
                    break
                column.step_toward_model_top()
                count += 1
            above.set(count + 0.5)
            odd.set(count % 2 == 1)

        self.runs += 1
        if self.runs == 1 or not self._once:
            state.for_each_column(produce)


@attach_variables(
    [doubled.read_only(), level.read_only(), edge.read_only(), is_odd.read_only()]
    + [result.own(), gaps.own()],
)
class Consumer:
    """Copies what the hook-scoped variables hold into variables of the host."""

    def __init__(self, name: str = "consumer") -> None:
        self.name = name

    def run(self, state: QuacsState) -> None:
        def consume(
            out: result,
            twice: doubled,
            number: level,
            above: Upper[edge],
            below: Lower[edge],
            odd: is_odd,
        ) -> None:
            flag = 10000.0 if odd.get() else 0.0
            out.set(twice.get() + 100.0 * number.get() + above.get() + 2.0 * below.get() + flag)

        def between(out: gaps, above: Above[level], below: Below[level]) -> None:
            total = 0
            if above is not None:
                total += above.get()
            if below is not None:
                total += 10 * below.get()
            out.set(total)

        state.for_each_cell(consume)
        state.for_each_interface(between)


def expected(host: Host) -> tuple[np.ndarray, np.ndarray]:
    """What `Consumer` gives `result` and `gaps` after `Producer` has run."""
    levels = np.arange(1, NLEVELS + 1)
    edges = (levels + 0.5) + 2.0 * (levels - 0.5)
    flag = 10000.0 if NLEVELS % 2 == 1 else 0.0
    cells = 2.0 * host.arrays["host_source"] + 100.0 * levels + edges + flag
    interfaces = np.append(levels, 0) + 10 * np.append(0, levels)
    return cells, np.tile(interfaces, (NCOLUMNS, 1))


def start(host: Host, hooks: dict[str, list[Parameterization]]) -> Runtime:
    runtime = Runtime(host, hooks, NAMES)
    host.allocate_registered_variables(runtime.register_variables())
    return runtime


@pytest.mark.parametrize("compiled", [False, True])
def test_values_pass_from_one_parameterization_to_the_next(compiled: bool) -> None:
    host = Host(compiled)
    runtime = start(host, {"step": [Producer(), Consumer()]})
    for _ in range(2):
        runtime.run_hook("step")
        cells, interfaces = expected(host)
        np.testing.assert_allclose(host.arrays["result"], cells, rtol=1e-15)
        np.testing.assert_array_equal(host.arrays["gaps"], interfaces)
        host.arrays["host_source"] += 1.0


def test_host_application_is_not_told_about_hook_scoped_variables() -> None:
    host = Host()
    runtime = Runtime(host, {"step": [Producer(), Consumer()]}, NAMES)
    requested = {spec.name for spec in runtime.register_variables()}
    assert requested == {"host_source", "result", "gaps"}
    host.allocate_registered_variables(runtime.register_variables())
    runtime.run_hook("step")
    assert host.created == ["result", "gaps"]
    assert set(host.grid_shapes()) == requested


@pytest.mark.parametrize("compiled", [False, True])
def test_hook_scoped_variables_are_zero_when_a_hook_starts(compiled: bool) -> None:
    host = Host(compiled)
    producer = Producer(once=True)
    runtime = start(host, {"first": [producer, Consumer()], "second": [producer, Consumer()]})
    runtime.run_hook("first")
    np.testing.assert_allclose(host.arrays["result"], expected(host)[0], rtol=1e-15)
    for label in ("first", "second"):
        # Nothing has set the variables in this hook, so nothing is left from the last one.
        runtime.run_hook(label)
        np.testing.assert_array_equal(host.arrays["result"], 0.0)
        np.testing.assert_array_equal(host.arrays["gaps"], 0)


@attach_variables([kept.own(), doubled.own(), result.own()])
class SetsOnce:
    """Sets two hook-scoped variables on its first run only, and copies them to the host
    on every run."""

    name = "sets_once"

    def __init__(self) -> None:
        self.runs = 0

    def run(self, state: QuacsState) -> None:
        def fill(not_cleared: kept, cleared: doubled) -> None:
            not_cleared.set(3.0)
            cleared.set(4.0)

        def copy(out: result, not_cleared: kept, cleared: doubled) -> None:
            out.set(not_cleared.get() + 10.0 * cleared.get())

        self.runs += 1
        if self.runs == 1:
            state.for_each_cell(fill)
        state.for_each_cell(copy)


@pytest.mark.parametrize("compiled", [False, True])
def test_variable_that_is_not_cleared_keeps_what_the_last_hook_left(compiled: bool) -> None:
    host = Host(compiled)
    parameterization = SetsOnce()
    runtime = start(host, {"first": [parameterization], "second": [parameterization]})
    runtime.run_hook("first")
    np.testing.assert_array_equal(host.arrays["result"], 43.0)
    for label in ("first", "second"):
        runtime.run_hook(label)
        np.testing.assert_array_equal(host.arrays["result"], 3.0)

    # Its owner must still run first in every hook that uses it.
    with pytest.raises(
        HookScopeError, match="'reader', which uses the hook-scoped variable 'kept'"
    ):
        Runtime(Host(), {"first": [SetsOnce()], "second": [OneRequest("reader", kept.read_only())]})


def test_memory_is_kept_between_hooks_and_follows_the_grid() -> None:
    memory = HookScopedMemory()
    specs = [doubled.own(), level.own(), edge.own(), is_odd.own()]
    first = memory.start(specs, NCOLUMNS, NLEVELS)
    stored = {
        name: (variable.array.shape, variable.array.dtype.name) for name, variable in first.items()
    }
    assert stored == {
        "doubled": ((NCOLUMNS, NLEVELS), "float64"),
        "level": ((NCOLUMNS, NLEVELS), "int64"),
        "edge": ((NCOLUMNS, NLEVELS + 1), "float64"),
        "is_odd": ((NCOLUMNS,), "bool"),
    }
    assert (first["edge"].shape, first["edge"].side) == (GridShape.INTERFACE, None)
    assert first["edge"].at("upper").side == "upper"
    assert first["edge"].at("upper").array is first["edge"].array
    for variable in first.values():
        variable.array[...] = 1

    again = memory.start(specs[:2], NCOLUMNS, NLEVELS)
    assert list(again) == ["doubled", "level"]
    assert again["doubled"].array is first["doubled"].array
    assert not again["doubled"].array.any()
    assert not again["level"].array.any()
    # A hook only clears the variables it uses.
    assert first["edge"].array.all()

    not_cleared = memory.start([kept.own()], NCOLUMNS, NLEVELS)["kept"].array
    assert not not_cleared.any()
    not_cleared[...] = 2.0
    assert memory.start([kept.own()], NCOLUMNS, NLEVELS)["kept"].array is not_cleared
    assert (not_cleared == 2.0).all()

    larger = memory.start(specs, NCOLUMNS + 1, NLEVELS)
    assert larger["doubled"].array.shape == (NCOLUMNS + 1, NLEVELS)
    assert not larger["is_odd"].array.any()


def test_hook_must_set_a_hook_scoped_variable_before_using_it() -> None:
    host = Host()
    with pytest.raises(HookScopeError, match="'consumer', .* before 'producer', which sets it"):
        Runtime(host, {"step": [Consumer(), Producer()]}, NAMES)
    with pytest.raises(
        HookScopeError, match="Hook 'later' runs 'consumer', .* but not 'producer', which sets"
    ):
        Runtime(host, {"step": [Producer()], "later": [Consumer()]}, NAMES)
    with pytest.raises(HookScopeError, match="no parameterization owns that variable"):
        Runtime(host, {"step": [Consumer()]}, NAMES)
    with pytest.raises(OverwriteVariableError):
        Runtime(host, {"step": [Producer(), Producer("another")]}, NAMES)

    # A variable can be used in every hook that sets it, and need not be used at all.
    producer = Producer()
    Runtime(host, {"first": [producer, Consumer()], "second": [producer], "third": []}, NAMES)


class pressure(PerCell[float]):
    """A hook-scoped variable with the name that the host gives to another variable"""

    units = "Pa"
    hook_scoped = True


class air_pressure(PerCell[float]):
    units = "Pa"


@attach_variables([pressure.own(), air_pressure.read_only(), result.own()])
class Pressures:
    name = "pressures"

    def run(self, state: QuacsState) -> None:
        def fill(scratch: pressure) -> None:
            scratch.set(1.0)

        def add(out: result, scratch: pressure, air: air_pressure) -> None:
            out.set(scratch.get() + 10.0 * air.get())

        state.for_each_cell(fill)
        state.for_each_cell(add)


@pytest.mark.parametrize("compiled", [False, True])
def test_hook_scoped_variable_is_not_the_host_variable_of_the_same_name(compiled: bool) -> None:
    host = Host(compiled)
    host.arrays["pressure"] = np.full((NCOLUMNS, NLEVELS), 5.0)
    host.shapes["pressure"] = GridShape.CELL
    runtime = Runtime(host, {"step": [Pressures()]}, {air_pressure: "pressure"})
    host.allocate_registered_variables(runtime.register_variables())
    runtime.run_hook("step")
    np.testing.assert_array_equal(host.arrays["result"], 51.0)
    np.testing.assert_array_equal(host.arrays["pressure"], 5.0)


@attach_variables([doubled.own(), edge.own(), is_odd.own(), result.own()])
class InOrder:
    """Names hook-scoped variables in the call, and tries to set one it cannot set."""

    name = "in_order"

    def run(self, state: QuacsState) -> None:
        def fill(column: Column, twice: Variable, above: Variable, odd: Variable[bool]) -> None:
            twice.set(3.0)
            above.set(4.0)
            odd.set(True)

        def add(out: Variable, twice: Variable, above: Variable, odd: Variable[bool]) -> None:
            out.set(twice.get() + above.get() + (10.0 if odd.get() else 0.0))

        def set_column(odd: Variable[bool]) -> None:
            odd.set(False)

        state.for_each_column(fill, "doubled", upper("edge"), is_odd)
        state.for_each_cell(add, result, doubled, upper(edge), "is_odd")
        with pytest.raises(ReadOnlyVariableError, match="'is_odd' cannot be set"):
            state.for_each_cell(set_column, is_odd)


@pytest.mark.parametrize("compiled", [False, True])
def test_hook_scoped_variables_can_be_named_in_the_call(compiled: bool) -> None:
    host = Host(compiled)
    start(host, {"step": [InOrder()]}).run_hook("step")
    # The column function stays in the lowest grid cell. The rest are still zero.
    np.testing.assert_array_equal(host.arrays["result"][:, 0], 17.0)
    np.testing.assert_array_equal(host.arrays["result"][:, 1:], 10.0)


def test_hook_scoped_variable_only_has_values_in_a_hook() -> None:
    host = Host()
    state = QuacsState(host, {})
    with pytest.raises(UnknownVariableError, match="'doubled'"):
        state.for_each_cell(lambda twice: None, doubled)


def test_definitions_that_cannot_be_hook_scoped_are_reported() -> None:
    with pytest.raises(ValueError, match="'time_step' cannot be hook-scoped"):

        class time_step(PerDomain[float]):
            units = "s"
            hook_scoped = True

    with pytest.raises(ValueError, match="'tracer' cannot be hook-scoped"):

        class tracer(PerCell[float]):
            units = "1"
            transported = True
            hook_scoped = True

    with pytest.raises(ValueError, match="'in_host' sets `clear_at_hook_start`"):

        class in_host(PerCell[float]):
            units = "1"
            clear_at_hook_start = False

    made = define("made", PerColumn[int], units="1", hook_scoped=True)
    assert made.own() == VariableSpec(
        "made", GridShape.COLUMN, "int", "1", "", Permissions.OWN, hook_scoped=True
    )
    assert made.read_only().hook_scoped
    assert made.own().clear_at_hook_start
    assert not result.own().hook_scoped

    not_cleared = define(
        "made", PerColumn[int], units="1", hook_scoped=True, clear_at_hook_start=False
    )
    assert not not_cleared.own().clear_at_hook_start
    assert not kept.read_only().clear_at_hook_start
    assert not_cleared.own() != made.own()


class OneRequest:
    """A parameterization that requests one variable and does nothing with it."""

    def __init__(self, name: str, spec: VariableSpec) -> None:
        self.name = name
        self._spec = spec

    def register_variables(self) -> list[VariableSpec]:
        return [self._spec]

    def run(self, state: QuacsState) -> None:
        pass


def test_requests_that_cannot_be_hook_scoped_are_reported() -> None:
    whole_domain = VariableSpec(
        "factor", GridShape.DOMAIN, "float", "1", "", Permissions.READ_ONLY, hook_scoped=True
    )
    with pytest.raises(ValueError, match="'factor' cannot be hook-scoped"):
        start(Host(), {"step": [OneRequest("first", whole_domain)]})

    in_host = define("doubled", PerCell[float], units="1")
    hooks: dict[str, list[Parameterization]] = {
        "step": [OneRequest("first", doubled.own())],
        "later": [OneRequest("second", in_host.update())],
    }
    with pytest.raises(ValueError, match=r"'first' \(CELL, float, 1, hook-scoped\) and 'second'"):
        start(Host(), hooks)
    not_cleared = define(
        "doubled", PerCell[float], units="1", hook_scoped=True, clear_at_hook_start=False
    )
    hooks["later"] = [OneRequest("second", not_cleared.update())]
    with pytest.raises(ValueError, match=r"'second' \(CELL, float, 1, hook-scoped, not cleared\)"):
        start(Host(), hooks)


def test_names_cannot_have_hook_scoped_variables() -> None:
    runtime = Runtime(Host(), {"step": [Producer()]}, {source: "host_source", doubled: "x2"})
    with pytest.raises(ValueError, match="hook-scoped variables, .* does not have: doubled"):
        runtime.register_variables()


CONFIG = """
import test_hook_scoped as tests

hooks = {"step": [tests.Producer(), tests.Consumer()]}
mapping = tests.NAMES
compiled = False
"""


def test_embedded_host_application_binds_only_its_own_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    path = tmp_path / "config.py"
    path.write_text(CONFIG)
    runtime = EmbeddedRuntime(path)
    assert {spec.name for spec in runtime.variables()} == {"host_source", "result", "gaps"}
    runtime.set_grid(NCOLUMNS, NLEVELS)
    host = Host()
    memory = {
        "host_source": host.arrays["host_source"],
        "result": np.zeros((NCOLUMNS, NLEVELS)),
        "gaps": np.zeros((NCOLUMNS, NLEVELS + 1), dtype=np.int32),
    }
    storage = {"host_source": Storage.FLOAT64, "result": Storage.FLOAT64, "gaps": Storage.INT32}
    for name, array in memory.items():
        runtime.bind_variable(name, array.ctypes.data, storage[name], *array.strides)
    with pytest.raises(UnknownVariableError):
        runtime.bind_variable("doubled", memory["result"].ctypes.data, Storage.FLOAT64, 8, 8)
    runtime.run_hook("step")
    cells, interfaces = expected(host)
    np.testing.assert_allclose(memory["result"], cells, rtol=1e-15)
    np.testing.assert_array_equal(memory["gaps"], interfaces)


def test_profiler_keeps_hook_scoped_variables_in_its_host() -> None:
    host = Host(compiled=True)
    ranges = {"doubled": (1.0, 2.0), "level": (1, 3), "edge": (0.0, 1.0)}
    report = profile(Consumer(), host, ranges, samples=4, mapping=NAMES)
    assert all(function.compiles for function in report.functions)
    assert set(report.starting_values) == {"doubled", "level", "edge", "is_odd"}
    assert report.ending_means["result"].min() > 100.0
    assert {"doubled", "level", "edge", "is_odd"} <= set(host.grid_shapes())
