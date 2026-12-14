# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of variables with an extra dimension: more than one value at each place."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pytest
from numba.core.errors import TypingError

from quacs import (
    HOST_SIZED,
    PerCell,
    PerSurfaceCell,
    QuacsState,
    Runtime,
    VariableSpec,
    attach_variables,
)
from quacs.accessors import Column, Variable
from quacs.array_host import ArrayHostAdapter
from quacs.exceptions import ReadOnlyVariableError, VariableNotFoundError
from quacs.profiler import profile
from quacs.shapes import GridShape

NCOLUMNS = 3
NLEVELS = 4
NLAYERS = 5

_STORAGE = {"float": np.float64, "int": np.int32, "bool": np.bool_}


class soil_moisture(PerSurfaceCell[float]):
    """A variable of the host application, with as many soil layers as the host has"""

    units = "m3 m-3"
    extra_dimension = HOST_SIZED


class top_soil_moisture(PerSurfaceCell[float]):
    units = "m3 m-3"


class soil_layers(PerSurfaceCell[int]):
    units = "1"


class band_weight(PerCell[float]):
    units = "1"
    hook_scoped = True
    extra_dimension = 2


class weighted(PerCell[float]):
    units = "1"


class Host(ArrayHostAdapter):
    """A host with soil moisture in layers, a plain variable, and one with three bands."""

    def __init__(self, compiled: bool) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        layers = np.arange(NCOLUMNS * NLAYERS, dtype=np.float64).reshape(NCOLUMNS, NLAYERS)
        self.arrays: dict[str, np.ndarray] = {
            "soil_moisture": 0.01 * layers,
            "plain": np.zeros((NCOLUMNS, NLEVELS)),
            "banded": np.zeros((NCOLUMNS, NLEVELS, 3)),
        }
        self.shapes: dict[str, GridShape] = {
            "soil_moisture": GridShape.SURFACE_CELL,
            "plain": GridShape.CELL,
            "banded": GridShape.CELL,
        }

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self.shapes

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        shape = self.view_shape(spec.shape, spec.extra_dimension)
        self.arrays[spec.name] = np.zeros(shape, _STORAGE[spec.dtype])
        self.shapes[spec.name] = spec.shape


@attach_variables([soil_moisture.read_only(), top_soil_moisture.own(), soil_layers.own()])
class TopLayer:
    """Picks the top layer out of the host application's soil moisture."""

    name = "top_layer"

    def run(self, state: QuacsState) -> None:
        def pick(
            column: Column, soil: soil_moisture, top: top_soil_moisture, layers: soil_layers
        ) -> None:
            top.set(soil.get(0))
            layers.set(soil.size())

        state.for_each_column(pick)


@attach_variables([band_weight.own()])
class Weights:
    name = "weights"

    def run(self, state: QuacsState) -> None:
        def fill(weight: band_weight) -> None:
            for band in range(weight.size()):
                weight.set(band + 1.0, band)

        state.for_each_cell(fill)


@attach_variables([band_weight.read_only(), weighted.own()])
class Weighted:
    name = "weighted"

    def run(self, state: QuacsState) -> None:
        def total(out: weighted, weight: band_weight) -> None:
            out.set(weight.get(0) + 10.0 * weight.get(1))

        state.for_each_cell(total)


@pytest.mark.parametrize("compiled", [False, True])
def test_host_sized_extra_dimension_has_the_size_the_host_gives_it(compiled: bool) -> None:
    host = Host(compiled)
    runtime = Runtime(host, {"step": [TopLayer()]})
    host.allocate_registered_variables(runtime.register_variables())
    runtime.run_hook("step")
    np.testing.assert_array_equal(
        host.arrays["top_soil_moisture"], host.arrays["soil_moisture"][:, 0]
    )
    assert (host.arrays["soil_layers"] == NLAYERS).all()


@pytest.mark.parametrize("compiled", [False, True])
def test_hook_scoped_variable_can_have_an_extra_dimension(compiled: bool) -> None:
    host = Host(compiled)
    runtime = Runtime(host, {"step": [Weights(), Weighted()]})
    host.allocate_registered_variables(runtime.register_variables())
    runtime.run_hook("step")
    assert "band_weight" not in host.arrays
    assert (host.arrays["weighted"] == 21.0).all()


def index_on_plain(plain: Variable, banded: Variable) -> None:
    plain.set(plain.get(0))


def no_index_to_get(plain: Variable, banded: Variable) -> None:
    plain.set(banded.get())


def no_index_to_set(plain: Variable, banded: Variable) -> None:
    banded.set(1.0)


def size_of_plain(plain: Variable, banded: Variable) -> None:
    plain.set(plain.size())


def past_the_end(plain: Variable, banded: Variable) -> None:
    plain.set(banded.get(banded.size()))


def before_the_start(plain: Variable, banded: Variable) -> None:
    banded.set(1.0, -1)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    ("func", "error", "message"),
    [
        (index_on_plain, (TypeError, TypingError), "takes no index"),
        (no_index_to_get, (TypeError, TypingError), "[Gg]ive an index|needs an index"),
        (no_index_to_set, (TypeError, TypingError), "[Gg]ive an index|needs an index"),
        (size_of_plain, (TypeError, TypingError), "has no size"),
        (past_the_end, IndexError, "outside of"),
        (before_the_start, IndexError, "outside of"),
    ],
)
def test_misuse_of_an_index_is_reported(
    compiled: bool,
    func: Callable[..., None],
    error: type[Exception] | tuple[type[Exception], ...],
    message: str,
) -> None:
    host = Host(compiled)
    with pytest.raises(error, match=message):
        QuacsState(host, {}).for_each_cell(func, "plain", "banded")
    assert not host.arrays["banded"].any()


@pytest.mark.parametrize("compiled", [False, True])
def test_extra_dimension_does_not_make_a_variable_settable(compiled: bool) -> None:
    def set_layer(soil: Variable) -> None:
        soil.set(1.0, 0)

    host = Host(compiled)
    before = host.arrays["soil_moisture"].copy()
    with pytest.raises(ReadOnlyVariableError):
        QuacsState(host, {}).for_each_cell(set_layer, "soil_moisture")
    np.testing.assert_array_equal(host.arrays["soil_moisture"], before)


def test_profiler_checks_functions_that_use_an_extra_dimension() -> None:
    report = profile(TopLayer(), Host(True), {"soil_moisture": (0.1, 0.4)}, samples=2)
    assert [function.compiles for function in report.functions] == [True]
    np.testing.assert_allclose(
        report.ending_means["top_soil_moisture"],
        report.starting_values["soil_moisture"],
        rtol=1e-14,
    )

    # The host creates the hook-scoped variable, with its extra dimension.
    host = Host(True)
    report = profile(Weighted(), host, {"band_weight": (1.0, 2.0)}, samples=2)
    assert [function.compiles for function in report.functions] == [True]
    assert host.arrays["band_weight"].shape == (NCOLUMNS, NLEVELS, 2)

    # A host cannot create a variable that it is meant to give the size of.
    host = Host(True)
    del host.arrays["soil_moisture"], host.shapes["soil_moisture"]
    with pytest.raises(VariableNotFoundError, match="'soil_moisture'"):
        profile(TopLayer(), host, {"soil_moisture": (0.1, 0.4)}, samples=2)
