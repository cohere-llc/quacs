# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of `EmbeddedRuntime`, with NumPy arrays standing in for a host application's memory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from quacs.embed import EmbeddedRuntime, Storage
from quacs.exceptions import HostConfigError, UnknownVariableError
from quacs.shapes import GridShape
from quacs.variables import Permissions, VariableSpec

NCOLUMNS = 5
NLEVELS = 4

CHECKS = """
from quacs import PerCell
from quacs.conformance import VerticalOrderCheck, default_checks

class height(PerCell[float]):
    \"\"\"Height of a grid cell\"\"\"

    units = "m"

params = [*default_checks(), VerticalOrderCheck(height, increases_upward=True)]
hooks = {{"step": [check for check in params]}}
compiled = {compiled}
mapping = {{height: "z"}}
"""

# A parameterization that multiplies a host variable by a value the host application sets.
SCALING = """
from quacs import VariableSpec, attach_variables
from quacs.shapes import GridShape
from quacs.variables import Permissions

@attach_variables([
    VariableSpec("factor", GridShape.DOMAIN, "float", "1", "", Permissions.READ_ONLY),
    VariableSpec("ozone", GridShape.CELL, "float", "1", "", Permissions.UPDATE),
])
class Scaling:
    name = "scaling"

    def run(self, state):
        def scale(ozone, factor):
            ozone.set(ozone.get() * factor)

        state.for_each_cell(scale, "ozone", "factor")


hooks = {"step": [Scaling()]}
"""


# A parameterization that copies the first and last values of a host variable with an
# extra dimension into a variable that the host application creates for it.
LAYERS = """
from quacs import HOST_SIZED, PerCell, PerSurfaceCell, attach_variables

class soil_moisture(PerSurfaceCell[float]):
    units = "m3 m-3"
    extra_dimension = HOST_SIZED

class wetness(PerCell[float]):
    units = "1"
    extra_dimension = 2

@attach_variables([soil_moisture.read_only(), wetness.own()])
class Wetness:
    name = "wetness"

    def run(self, state):
        def fill(column, soil, wet):
            deepest = soil.size() - 1
            while True:
                wet.set(soil.get(0), 0)
                wet.set(soil.get(deepest), 1)
                if column.at_model_top():
                    break
                column.step_toward_model_top()

        state.for_each_column(fill, soil_moisture, wetness)


hooks = {{"step": [Wetness()]}}
compiled = {compiled}
mapping = {{soil_moisture: "smois"}}
"""


def write(folder: Path, text: str) -> Path:
    path = folder / "config.py"
    path.write_text(text)
    return path


def allocate(spec: VariableSpec, storage: Storage) -> np.ndarray:
    """Host memory for a variable, with the model top first for a variable with levels."""
    types = {
        Storage.FLOAT32: np.float32,
        Storage.FLOAT64: np.float64,
        Storage.INT32: np.int32,
        Storage.INT64: np.int64,
        Storage.BOOL: np.bool_,
    }
    shapes = {
        GridShape.CELL: (NCOLUMNS, NLEVELS),
        GridShape.INTERFACE: (NCOLUMNS, NLEVELS + 1),
        GridShape.DOMAIN: (),
    }
    return np.zeros(shapes.get(spec.shape, (NCOLUMNS,)), dtype=types[storage])


def bind(runtime: EmbeddedRuntime, name: str, array: np.ndarray, storage: Storage) -> None:
    """Binds an array that holds the model top first, as a host application might."""
    if array.ndim == 2:
        surface_first = array[:, ::-1]
        runtime.bind_variable(name, surface_first.ctypes.data, storage, *surface_first.strides)
    else:
        runtime.bind_variable(name, array.ctypes.data, storage, *array.strides)


def start(
    folder: Path, compiled: bool, storages: dict[str, Storage]
) -> tuple[EmbeddedRuntime, dict[str, np.ndarray]]:
    """Runtime for the conformance checks, with every variable created and bound."""
    runtime = EmbeddedRuntime(write(folder, CHECKS.format(compiled=compiled)))
    runtime.set_grid(NCOLUMNS, NLEVELS)
    memory = {}
    for spec in runtime.variables():
        storage = storages[spec.dtype]
        memory[spec.name] = allocate(spec, storage)
        bind(runtime, spec.name, memory[spec.name], storage)
    memory["z"][...] = 100.0 * np.arange(NLEVELS, 0, -1)
    return runtime, memory


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "storages",
    [
        {"float": Storage.FLOAT64, "int": Storage.INT32, "bool": Storage.BOOL},
        {"float": Storage.FLOAT32, "int": Storage.INT64, "bool": Storage.INT32},
    ],
)
def test_conformance_checks_pass_in_host_memory(
    tmp_path: Path, compiled: bool, storages: dict[str, Storage]
) -> None:
    runtime, memory = start(tmp_path, compiled, storages)
    assert runtime.check_conformance().passed
    for _ in range(3):
        runtime.run_hook("step")
    report = runtime.check_conformance()
    assert report.passed, str(report)

    # The host should see the results in its native layout, with the model top first.
    np.testing.assert_array_equal(memory["quacs_check_level"][0], [4, 3, 2, 1])
    np.testing.assert_array_equal(memory["quacs_check_interface_number"][0], [5, 4, 3, 2, 1])
    np.testing.assert_array_equal(memory["quacs_check_cell_tag"][:, 0], [1, 2, 3, 4, 5])

    # A bool stored as an integer is exactly 0 or 1.
    assert set(np.unique(memory["quacs_check_column_swept"]).tolist()) == {1}
    assert set(np.unique(memory["quacs_check_is_boundary"]).tolist()) == {0, 1}


def test_variables_are_described_for_the_host(tmp_path: Path) -> None:
    runtime = EmbeddedRuntime(write(tmp_path, CHECKS.format(compiled=False)))
    specs = {spec.name: spec for spec in runtime.variables()}
    assert "height" not in specs
    assert specs["z"].permissions is Permissions.READ_ONLY
    assert specs["quacs_check_tracer"].permissions is Permissions.OWN
    assert specs["quacs_check_tracer"].transported
    names = [runtime.variable_info(index)[0] for index in range(len(specs))]
    assert names == list(specs)
    assert runtime.variable_info(names.index("quacs_check_tracer")) == (
        "quacs_check_tracer",
        "1",
        "Set to 1 once",
        1,
        1,
        3,
        True,
        0,
    )


def test_variable_can_move_in_memory(tmp_path: Path) -> None:
    storages = {"float": Storage.FLOAT64, "int": Storage.INT32, "bool": Storage.BOOL}
    runtime, memory = start(tmp_path, True, storages)
    runtime.run_hook("step")
    moved = memory["quacs_check_cell_visits"].copy()
    bind(runtime, "quacs_check_cell_visits", moved, Storage.INT32)
    runtime.run_hook("step")
    assert runtime.check_conformance().passed
    assert (moved == 2).all()
    assert (memory["quacs_check_cell_visits"] == 1).all()


def test_domain_value_is_read_from_host_memory(tmp_path: Path) -> None:
    runtime = EmbeddedRuntime(write(tmp_path, SCALING))
    runtime.set_grid(NCOLUMNS, NLEVELS)
    factor = np.array(2.0)
    ozone = np.ones((NCOLUMNS, NLEVELS))
    bind(runtime, "factor", factor, Storage.FLOAT64)
    bind(runtime, "ozone", ozone, Storage.FLOAT64)
    runtime.run_hook("step")
    factor[...] = 5.0
    runtime.run_hook("step")
    assert (ozone == 10.0).all()


@pytest.mark.parametrize("compiled", [False, True])
def test_extra_dimension_is_bound_wherever_the_host_keeps_it(
    tmp_path: Path, compiled: bool
) -> None:
    nlayers = 3
    runtime = EmbeddedRuntime(write(tmp_path, LAYERS.format(compiled=compiled)))
    info = {runtime.variable_info(index)[0]: runtime.variable_info(index)[7] for index in (0, 1)}
    assert info == {"smois": -1, "wetness": 2}
    runtime.set_grid(NCOLUMNS, NLEVELS)

    # The host keeps soil moisture by layer and then column, and wetness by column, then
    # value, then level from the model top down.
    smois = np.arange(nlayers * NCOLUMNS, dtype=np.float32).reshape(nlayers, NCOLUMNS)
    wetness = np.zeros((NCOLUMNS, 2, NLEVELS))
    runtime.bind_variable(
        "smois", smois.ctypes.data, Storage.FLOAT32, smois.strides[1], 0, smois.strides[0], nlayers
    )
    surface = wetness[:, :, ::-1]
    runtime.bind_variable(
        "wetness",
        surface.ctypes.data,
        Storage.FLOAT64,
        surface.strides[0],
        surface.strides[2],
        surface.strides[1],
        2,
    )
    runtime.run_hook("step")
    np.testing.assert_array_equal(wetness[:, 0, :], np.tile(smois[0][:, np.newaxis], NLEVELS))
    np.testing.assert_array_equal(wetness[:, 1, :], np.tile(smois[-1][:, np.newaxis], NLEVELS))

    with pytest.raises(ValueError, match="`extra_size` must be at least 1, not 0"):
        runtime.bind_variable("smois", smois.ctypes.data, Storage.FLOAT32, smois.strides[1])
    with pytest.raises(ValueError, match=r"has shape \(5, 4, 3\), but .* needs shape \(5, 4, 2\)"):
        runtime.bind_variable("wetness", wetness.ctypes.data, Storage.FLOAT64, 64, 8, 32, 3)


def test_unbound_variable_is_reported(tmp_path: Path) -> None:
    runtime = EmbeddedRuntime(write(tmp_path, SCALING))
    with pytest.raises(HostConfigError, match="grid has not been set"):
        runtime.run_hook("step")
    runtime.set_grid(NCOLUMNS, NLEVELS)
    bind(runtime, "ozone", np.ones((NCOLUMNS, NLEVELS)), Storage.FLOAT64)
    with pytest.raises(HostConfigError, match="not been bound: factor"):
        runtime.run_hook("step")


def test_wrong_bindings_are_reported(tmp_path: Path) -> None:
    runtime = EmbeddedRuntime(write(tmp_path, SCALING))
    runtime.set_grid(NCOLUMNS, NLEVELS)
    ozone = np.ones((NCOLUMNS, NLEVELS), dtype=np.int32)
    with pytest.raises(ValueError, match="stored as int32"):
        bind(runtime, "ozone", ozone, Storage.INT32)
    with pytest.raises(UnknownVariableError):
        bind(runtime, "temperature", ozone, Storage.INT32)
    with pytest.raises(ValueError, match="null address"):
        runtime.bind_variable("ozone", 0, Storage.FLOAT64)


def test_bad_configuration_files_are_reported(tmp_path: Path) -> None:
    with pytest.raises(HostConfigError, match="does not define: hooks"):
        EmbeddedRuntime(write(tmp_path, "parameterizations = []"))
    with pytest.raises(HostConfigError, match="could not be run: NameError"):
        EmbeddedRuntime(write(tmp_path, "parameterizations = missing"))
    with pytest.raises(HostConfigError, match="could not be run: FileNotFoundError"):
        EmbeddedRuntime(str(tmp_path / "missing.py"))
    with pytest.raises(HostConfigError, match="for a QUACS variable definition"):
        EmbeddedRuntime(write(tmp_path, "parameterizations = []\nhooks = {}\nmapping = {'a': 1}"))


def test_classes_in_place_of_instances_and_names_are_reported(tmp_path: Path) -> None:
    with pytest.raises(
        TypeError, match=r"`Scaling` is a class. Use an instance of it: `Scaling\(\)`"
    ):
        EmbeddedRuntime(write(tmp_path, SCALING.replace("[Scaling()]", "[Scaling]")))


def test_conflicting_requests_are_reported(tmp_path: Path) -> None:
    conflict = SCALING.replace(
        'hooks = {"step": [Scaling()]}',
        """
from quacs import PerInterface, attach_variables

class flux(PerInterface[float]):
    units = "1"


@attach_variables([
    flux.own(),
])
class Other:
    name = "other"

    def run(self, state):
        pass


hooks = {"step": [Scaling(), Other()]}
mapping = {flux: "ozone"}""",
    )
    runtime = EmbeddedRuntime(write(tmp_path, conflict))
    with pytest.raises(ValueError, match="'ozone' is a INTERFACE float for 'other'"):
        runtime.variables()
