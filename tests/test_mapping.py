# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of mapped variables: variables calculated from a host application's variables."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pytest

from quacs import (
    Mapped,
    PerCell,
    PerDomain,
    PerInterface,
    PerSurfaceCell,
    QuacsState,
    Runtime,
    VariableSpec,
    attach_variables,
    define,
    element,
)
from quacs.accessors import Above, Below, Column, Lower, Upper, lower, upper
from quacs.array_host import ArrayHostAdapter
from quacs.embed import EmbeddedRuntime
from quacs.exceptions import HostConfigError, ReadOnlyVariableError
from quacs.mapping import variable_map
from quacs.profiler import profile
from quacs.shapes import GridShape
from quacs.variables import Permissions

NCOLUMNS = 3
NLEVELS = 4
NLAYERS = 5
VAPOR = 1.6
MOLAR_MASS = 0.048

_STORAGE = {"float": np.float64, "int": np.int32, "bool": np.bool_}


# Variables of the host application, by its names and in its units


class theta(PerCell[float]):
    units = "K"


class exner(PerCell[float]):
    units = "1"


class qv(PerCell[float]):
    units = "kg kg-1"


class rho(PerCell[float]):
    units = "kg m-3"


class zgrid(PerInterface[float]):
    units = "m"


class smois(PerSurfaceCell[float]):
    units = "m3 m-3"
    extra_dimension = NLAYERS


class rain(PerSurfaceCell[float]):
    units = "mm"


# The mass mixing ratio of ozone, which has the name that the parameterizations use for
# its concentration
ozone_tracer = define("ozone", PerCell[float], units="kg kg-1")


# Variables that the parameterizations use


class time_step(PerDomain[float]):
    units = "s"


class temperature(PerCell[float]):
    units = "K"


class density(PerCell[float]):
    units = "mol m-3"


class thickness(PerCell[float]):
    units = "m"


class height(PerInterface[float]):
    units = "km"


class top_soil_moisture(PerSurfaceCell[float]):
    units = "m3 m-3"


class rain_rate(PerSurfaceCell[float]):
    units = "m s-1"


class minutes(PerDomain[float]):
    units = "min"


class ozone(PerCell[float]):
    units = "mol m-3"
    transported = True


class result(PerCell[float]):
    units = "1"
    extra_dimension = 6


def temperature_of(theta: float, exner: float, qv: float) -> float:
    return theta / (1.0 + VAPOR * qv) * exner


def density_of(temperature: float, rho: float) -> float:
    return rho / (0.029 * temperature)


def difference(top: float, bottom: float) -> float:
    return top - bottom


def unchanged(value: float) -> float:
    return value


def rate(amount: float, time_step: float, factor: float) -> float:
    return factor * amount / time_step


def scaled(value: float, factor: float) -> float:
    return value * factor


def unscaled(value: float, stored: float, factor: float) -> float:
    return value / factor


def concentration(mixing_ratio: float, rho: float, molar_mass: float) -> float:
    return mixing_ratio * rho / molar_mass


def mixing_ratio(concentration: float, mixing_ratio: float, rho: float, molar_mass: float) -> float:
    return concentration * molar_mass / rho


MAPPING: dict[Any, str | Mapped] = {
    time_step: "dt",
    temperature: Mapped(temperature_of, [theta, exner, qv]),
    density: Mapped(density_of, [temperature, rho]),
    thickness: Mapped(difference, [upper(zgrid), lower(zgrid)]),
    height: Mapped(scaled, [zgrid, 1.0e-3], write=unscaled, to=zgrid),
    top_soil_moisture: Mapped(unchanged, [element(smois, 1)]),
    rain_rate: Mapped(rate, [rain, time_step, 1.0e-3]),
    minutes: Mapped(scaled, [time_step, 1.0 / 60.0]),
    ozone: Mapped(
        concentration, [ozone_tracer, rho, MOLAR_MASS], write=mixing_ratio, to=ozone_tracer
    ),
}


class Host(ArrayHostAdapter):
    """A host with the variables that the mapped variables are calculated from."""

    def __init__(self, compiled: bool, precision: type = np.float64) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        rng = np.random.default_rng(0)
        cells = (NCOLUMNS, NLEVELS)
        self.precision = precision
        self.arrays: dict[str, np.ndarray] = {
            "theta": rng.uniform(280.0, 400.0, cells).astype(precision),
            "exner": rng.uniform(0.3, 1.0, cells).astype(precision),
            "qv": rng.uniform(0.0, 0.02, cells).astype(precision),
            "rho": rng.uniform(0.1, 1.2, cells).astype(precision),
            "zgrid": np.cumsum(rng.uniform(50.0, 500.0, (NCOLUMNS, NLEVELS + 1)), axis=1),
            "smois": rng.uniform(0.1, 0.4, (NCOLUMNS, NLAYERS)),
            "rain": rng.uniform(0.0, 5.0, NCOLUMNS),
            "dt": np.array(600.0),
        }
        self.shapes: dict[str, GridShape] = {
            "theta": GridShape.CELL,
            "exner": GridShape.CELL,
            "qv": GridShape.CELL,
            "rho": GridShape.CELL,
            "zgrid": GridShape.INTERFACE,
            "smois": GridShape.SURFACE_CELL,
            "rain": GridShape.SURFACE_CELL,
            "dt": GridShape.DOMAIN,
        }
        self.created: dict[str, VariableSpec] = {}

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self.shapes

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        self.created[spec.name] = spec
        # A tracer is held with the precision of the host application's own variables.
        dtype = self.precision if spec.transported else _STORAGE[spec.dtype]
        shape = self.view_shape(spec.shape, spec.extra_dimension)
        self.arrays[spec.name] = np.zeros(shape, dtype)
        self.shapes[spec.name] = spec.shape

    def double(self, name: str) -> np.ndarray:
        """A variable as double precision values."""
        return self.arrays[name].astype(np.float64)

    def temperature(self) -> np.ndarray:
        return self.double("theta") / (1.0 + VAPOR * self.double("qv")) * self.double("exner")


@attach_variables(
    [
        temperature.read_only(),
        density.read_only(),
        thickness.read_only(),
        top_soil_moisture.read_only(),
        rain_rate.read_only(),
        minutes.read_only(),
        result.own(),
    ]
)
class Reader:
    """Copies each mapped variable into a variable that the host application holds."""

    name = "reader"

    def run(self, state: QuacsState) -> None:
        def copy(
            temperature: temperature,
            density: density,
            thickness: thickness,
            soil: top_soil_moisture,
            rain_rate: rain_rate,
            minutes: Annotated[float, minutes],
            result: result,
        ) -> None:
            result.set(temperature.get(), 0)
            result.set(density.get(), 1)
            result.set(thickness.get(), 2)
            result.set(soil.get(), 3)
            result.set(rain_rate.get(), 4)
            result.set(minutes, 5)

        state.for_each_cell(copy)


def start(host: Host, *parameterizations: Any) -> Runtime:
    runtime = Runtime(host, {"step": list(parameterizations)}, MAPPING)
    host.allocate_registered_variables(runtime.register_variables())
    return runtime


def expected(host: Host) -> np.ndarray:
    """What `Reader` sets `result` to."""
    values = np.empty((NCOLUMNS, NLEVELS, 6))
    values[..., 0] = host.temperature()
    values[..., 1] = host.double("rho") / (0.029 * host.temperature())
    values[..., 2] = np.diff(host.arrays["zgrid"], axis=1)
    values[..., 3] = host.arrays["smois"][:, 1, np.newaxis]
    values[..., 4] = 1.0e-3 * host.arrays["rain"][:, np.newaxis] / host.arrays["dt"]
    values[..., 5] = host.arrays["dt"] / 60.0
    return values


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("precision", [np.float64, np.float32])
def test_mapped_variables_are_calculated_from_host_variables(
    compiled: bool, precision: type
) -> None:
    host = Host(compiled, precision)
    runtime = start(host, Reader())
    runtime.run_hook("step")
    np.testing.assert_allclose(host.arrays["result"], expected(host), rtol=1e-15)

    # The values follow the host application's variables, including the time step.
    host.arrays["theta"] += 10.0
    host.arrays["dt"][...] = 300.0
    runtime.run_hook("step")
    np.testing.assert_allclose(host.arrays["result"], expected(host), rtol=1e-15)


def test_host_is_asked_for_the_variables_behind_mapped_variables() -> None:
    host = Host(False)
    specs = Runtime(host, {"step": [Reader(), Ozone()]}, MAPPING).register_variables()
    requested = {(spec.name, spec.permissions) for spec in specs}
    assert requested == {
        *((name, Permissions.READ_ONLY) for name in ("theta", "exner", "qv", "rho", "zgrid")),
        *((name, Permissions.READ_ONLY) for name in ("smois", "rain", "dt", "ozone")),
        ("result", Permissions.OWN),
        ("ozone", Permissions.OWN),
    }
    created = next(
        spec for spec in specs if spec.permissions is Permissions.OWN and spec.name == "ozone"
    )
    assert (created.units, created.transported, created.requested_by) == ("kg kg-1", True, "ozone")
    smois_spec = next(spec for spec in specs if spec.name == "smois")
    assert smois_spec.extra_dimension == NLAYERS

    # A variable that one parameterization sets and a later one reads is still stored.
    @attach_variables([height.update()])
    class Lift:
        name = "lift"

        def run(self, state: QuacsState) -> None:
            pass

    @attach_variables([height.read_only()])
    class Measure:
        name = "measure"

        def run(self, state: QuacsState) -> None:
            pass

    specs = Runtime(host, {"step": [Lift(), Measure()]}, MAPPING).register_variables()
    assert {(spec.name, spec.permissions) for spec in specs} == {
        ("zgrid", Permissions.READ_ONLY),
        ("zgrid", Permissions.UPDATE),
    }


@attach_variables([ozone.own()])
class Ozone:
    """Sets the concentration of ozone, then halves it."""

    name = "ozone"

    def run(self, state: QuacsState) -> None:
        def fill(ozone: ozone, level: float) -> None:
            ozone.set(level)

        def halve(ozone: ozone) -> None:
            ozone.set(0.5 * ozone.get())

        state.for_each_cell(fill, level=2.0e-6)
        state.for_each_cell(halve)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("precision", [np.float64, np.float32])
def test_setting_a_mapped_variable_stores_a_converted_value(
    compiled: bool, precision: type
) -> None:
    host = Host(compiled, precision)
    runtime = start(host, Ozone())
    runtime.run_hook("step")
    # The host application holds a mass mixing ratio, in its own precision.
    assert host.arrays["ozone"].dtype == precision
    tolerance = 1e-15 if precision is np.float64 else 2e-7
    np.testing.assert_allclose(
        host.double("ozone"), 1.0e-6 * MOLAR_MASS / host.double("rho"), rtol=tolerance
    )

    # A value is calculated at full precision from what the host application holds.
    def copy(ozone: ozone, copied: Any) -> None:
        copied.set(ozone.get())

    host.arrays["copied"] = np.zeros((NCOLUMNS, NLEVELS))
    host.shapes["copied"] = GridShape.CELL
    QuacsState(host, variable_map(MAPPING)).for_each_cell(copy, copied="copied")
    np.testing.assert_allclose(
        host.arrays["copied"], host.double("ozone") * host.double("rho") / MOLAR_MASS, rtol=1e-15
    )


def test_mapped_variables_calculated_the_same_way_share_compiled_code() -> None:
    species = [define(name, PerCell[float], units="mol m-3") for name in ("a", "b", "c")]
    tracers = [define(f"{name}_tracer", PerCell[float], units="kg kg-1") for name in "abc"]
    mapping = {
        definition: Mapped(concentration, [tracer, rho, molar_mass], write=mixing_ratio, to=tracer)
        for definition, tracer, molar_mass in zip(species, tracers, (0.03, 0.05, 0.07))
    }

    def halve(amount: Any) -> None:
        amount.set(0.5 * amount.get())

    class Halve:
        name = "halve"

        def register_variables(self) -> list[VariableSpec]:
            return [definition.own() for definition in species]

        def run(self, state: QuacsState) -> None:
            for definition in species:
                state.for_each_cell(halve, definition)

    host = Host(True)
    runtime = Runtime(host, {"step": [Halve()]}, mapping)
    host.allocate_registered_variables(runtime.register_variables())
    for name in "abc":
        host.arrays[f"{name}_tracer"][...] = 1.0
    runtime.run_hook("step")
    for name in "abc":
        np.testing.assert_allclose(host.arrays[f"{name}_tracer"], 0.5, rtol=1e-15)
    (kernel,) = host._engine._kernels.values()  # type: ignore[union-attr]
    assert len(kernel.signatures) == 1


@attach_variables([thickness.read_only(), temperature.read_only(), height.update(), result.own()])
class Levels:
    """Uses mapped variables in column and interface functions, and next to the place a
    function is applied to."""

    name = "levels"

    def run(self, state: QuacsState) -> None:
        def depth(column: Column, thickness: thickness, result: result) -> None:
            total = 0.0
            while True:
                total += thickness.get()
                result.set(total, 0)
                if column.at_model_top():
                    break
                column.step_toward_model_top()

        def neighbors(above: Above[temperature], below: Below[temperature], height: height) -> None:
            warmer = (0.0 if above is None else above.get()) - (
                0.0 if below is None else below.get()
            )
            height.set(height.get() + warmer)

        def edges(top: Upper[height], bottom: Lower[height], result: result) -> None:
            result.set(top.get() - bottom.get(), 1)

        state.for_each_column(depth)
        state.for_each_interface(neighbors)
        state.for_each_cell(edges)


@pytest.mark.parametrize("compiled", [False, True])
def test_mapped_variables_in_column_and_interface_functions(compiled: bool) -> None:
    host = Host(compiled)
    zgrid_before = host.arrays["zgrid"].copy()
    runtime = start(host, Levels())
    runtime.run_hook("step")

    np.testing.assert_allclose(
        host.arrays["result"][..., 0], np.cumsum(np.diff(zgrid_before, axis=1), axis=1), rtol=1e-15
    )
    padded = np.pad(host.temperature(), ((0, 0), (1, 1)))
    # `height` is in km, and the host application holds it in m.
    zgrid_after = 1.0e3 * (1.0e-3 * zgrid_before + padded[:, 1:] - padded[:, :-1])
    np.testing.assert_allclose(host.arrays["zgrid"], zgrid_after, rtol=1e-13)
    np.testing.assert_allclose(
        host.arrays["result"][..., 1], 1.0e-3 * np.diff(zgrid_after, axis=1), rtol=1e-9
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_mapped_variable_that_cannot_be_set_is_reported(compiled: bool) -> None:
    def warm(temperature: temperature) -> None:
        temperature.set(300.0)

    def lift(column: Column, temperature: temperature) -> None:
        temperature.set(300.0)

    def stretch(top: Upper[height]) -> None:
        top.set(1.0)

    host = Host(compiled)
    state = QuacsState(host, variable_map(MAPPING))
    theta_before = host.arrays["theta"].copy()
    with pytest.raises(ReadOnlyVariableError, match="'temperature' .* has no `write` function"):
        state.for_each_cell(warm)
    with pytest.raises(ReadOnlyVariableError, match="'temperature' .* has no `write` function"):
        state.for_each_column(lift)
    with pytest.raises(ReadOnlyVariableError, match="'height' .* Use for_each_column"):
        state.for_each_cell(stretch)
    np.testing.assert_array_equal(host.arrays["theta"], theta_before)

    @attach_variables([temperature.update()])
    class Warm:
        name = "warm"

        def run(self, state: QuacsState) -> None:
            pass

    with pytest.raises(ReadOnlyVariableError, match="'warm' requests it with update\\(\\)"):
        Runtime(host, {"step": [Warm()]}, MAPPING).register_variables()


def test_mappings_that_cannot_be_calculated_are_explained() -> None:
    class scoped(PerCell[float]):
        units = "1"
        hook_scoped = True

    with pytest.raises(ValueError, match="calculated from each other: density -> temperature"):
        variable_map(
            {density: Mapped(unchanged, [temperature]), temperature: Mapped(unchanged, [density])}
        )
    with pytest.raises(ValueError, match="'zgrid'.* must be given with upper\\(\\) or lower\\(\\)"):
        variable_map({thickness: Mapped(unchanged, [zgrid])})
    with pytest.raises(ValueError, match="SURFACE_CELL variable cannot be calculated from a CELL"):
        variable_map({rain_rate: Mapped(unchanged, [theta])})
    with pytest.raises(ValueError, match="'smois', which has an extra dimension"):
        variable_map({top_soil_moisture: Mapped(unchanged, [smois])})
    with pytest.raises(ValueError, match=f"Index {NLAYERS} is outside"):
        variable_map({top_soil_moisture: Mapped(unchanged, [element(smois, NLAYERS)])})
    with pytest.raises(ValueError, match="'scoped', which is hook-scoped"):
        variable_map({temperature: Mapped(unchanged, [scoped])})
    with pytest.raises(ValueError, match="'zgrid', which is a INTERFACE variable"):
        variable_map({temperature: Mapped(unchanged, [theta], write=unscaled, to=zgrid)})
    with pytest.raises(ValueError, match="'temperature' is mapped in two ways"):
        variable_map(
            {
                temperature: "t",
                define("temperature", PerCell[float], units="K"): MAPPING[temperature],
            }
        )
    with pytest.raises(TypeError, match="Give the variable's definition, not its name"):
        variable_map({thickness: Mapped(difference, [upper("zgrid"), lower("zgrid")])})
    with pytest.raises(TypeError, match="`write` and `to` are given together"):
        Mapped(unchanged, [theta], write=unscaled)


CONFIG = """
import test_mapping as tests

hooks = {"step": [tests.Reader()]}
{name} = tests.MAPPING
compiled = False
"""


def test_configuration_file_gives_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "config.py"
    path.write_text(CONFIG.replace("{name}", "mapping"))
    names = {spec.name for spec in EmbeddedRuntime(path).variables()}
    assert names == {"theta", "exner", "qv", "rho", "zgrid", "smois", "rain", "dt", "result"}

    path.write_text(CONFIG.replace("{name}", "names"))
    with pytest.raises(HostConfigError, match="`names`, which is now called `mapping`"):
        EmbeddedRuntime(path)


def test_profiler_does_not_take_mapped_variables() -> None:
    ranges = {name: (0.0, 1.0) for name in ("temperature", "density", "thickness")}
    ranges |= {name: (0.0, 1.0) for name in ("top_soil_moisture", "rain_rate", "minutes")}
    with pytest.raises(ValueError, match="cannot be profiled with a `mapping` that calculates"):
        profile(Reader(), Host(False), ranges, samples=2, mapping=MAPPING)
