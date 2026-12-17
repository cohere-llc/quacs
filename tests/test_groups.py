# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of groups of variables: variables that a function receives as one argument."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

import numpy as np
import pytest

from quacs import (
    Mapped,
    PerCell,
    PerColumn,
    PerDomain,
    PerInterface,
    QuacsState,
    Runtime,
    VariableGroup,
    VariableSpec,
)
from quacs.accessors import Above, Below, Column, Lower, Upper, above, below, lower, upper
from quacs.array_host import ArrayHostAdapter
from quacs.exceptions import ReadOnlyVariableError
from quacs.mapping import variable_map
from quacs.profiler import SimpleHost, profile
from quacs.shapes import GridShape

NCOLUMNS = 3
NLEVELS = 4


class vapor(PerCell[float]):
    units = "kg m-3"


class liquid(PerCell[float]):
    units = "kg m-3"


class ice(PerCell[float]):
    units = "kg m-3"
    hook_scoped = True


class efficiency(PerDomain[float]):
    units = "1"


class rain(PerColumn[float]):
    units = "kg m-2"


class flux(PerInterface[float]):
    units = "kg m-2 s-1"


class result(PerCell[float]):
    units = "1"


class liquid_grams(PerCell[float]):
    """The liquid water that the host application holds, in other units"""

    units = "g m-3"


def total(members: Any) -> float:
    return float(np.float64(members[0].get()) + np.float64(members[1].get()))


def condense(members: Any, fraction: float) -> None:
    """Moves a fraction of the first member to the second, scaled by the third."""
    moved = fraction * members[2] * np.float64(members[0].get())
    members[0].set(np.float64(members[0].get()) - moved)
    members[1].set(np.float64(members[1].get()) + moved)


METHODS = {"total": total, "condense": condense}
WATER = VariableGroup("water", [vapor, liquid, efficiency], METHODS)


def first(members: Any) -> float:
    return float(members[0].get())


FLUX = VariableGroup("flux", [flux], {"first": first})


def to_grams(kilograms: float) -> float:
    return 1.0e3 * kilograms


def to_kilograms(grams: float, kilograms: float) -> float:
    return 1.0e-3 * grams


MAPPING: dict[Any, Mapped] = {
    liquid_grams: Mapped(to_grams, [liquid], write=to_kilograms, to=liquid)
}


class Host(ArrayHostAdapter):
    """A host with water in two forms, and the rain that has fallen from each column."""

    def __init__(self, compiled: bool, precision: type = np.float64) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        rng = np.random.default_rng(0)
        cells = (NCOLUMNS, NLEVELS)
        self.arrays: dict[str, np.ndarray] = {
            "vapor": rng.uniform(1.0e-3, 2.0e-2, cells).astype(precision),
            "liquid": rng.uniform(0.0, 1.0e-3, cells).astype(precision),
            "rain": np.zeros(NCOLUMNS),
            "efficiency": np.array(0.5),
            "flux": rng.uniform(0.0, 1.0, (NCOLUMNS, NLEVELS + 1)),
            "result": np.ones(cells),
        }
        self.shapes: dict[str, GridShape] = {
            "vapor": GridShape.CELL,
            "liquid": GridShape.CELL,
            "rain": GridShape.COLUMN,
            "efficiency": GridShape.DOMAIN,
            "flux": GridShape.INTERFACE,
            "result": GridShape.CELL,
        }

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self.shapes

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        self.arrays[spec.name] = np.zeros(self.view_shape(spec.shape, spec.extra_dimension))
        self.shapes[spec.name] = spec.shape

    def double(self, name: str) -> np.ndarray:
        return self.arrays[name].astype(np.float64)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("precision", [np.float64, np.float32])
def test_function_uses_the_methods_of_a_group(compiled: bool, precision: type) -> None:
    def cool(water: Any, result: Any) -> None:
        before = water.total()
        water.condense(0.2)
        result.set(water.total() - before)

    def settle(column: Column, water: Any) -> None:
        while not column.at_model_top():
            column.step_toward_model_top()
        water.condense(1.0)

    host = Host(compiled, precision)
    vapor_before, liquid_before = host.double("vapor"), host.double("liquid")
    state = QuacsState(host, {})
    state.for_each_cell(cool, WATER, "result")

    tolerance = 1e-15 if precision is np.float64 else 1e-6
    moved = 0.2 * 0.5 * vapor_before
    np.testing.assert_allclose(host.double("vapor"), vapor_before - moved, rtol=tolerance)
    np.testing.assert_allclose(host.double("liquid"), liquid_before + moved, rtol=tolerance)
    # The total is unchanged, to the precision that the host application holds.
    np.testing.assert_allclose(host.arrays["result"], 0.0, atol=tolerance * 0.03)

    # The value of a variable with one value for the whole domain is read again in
    # every call.
    host.arrays["efficiency"][...] = 1.0
    vapor_before = host.double("vapor")
    state.for_each_cell(cool, WATER, "result")
    np.testing.assert_allclose(host.double("vapor"), 0.8 * vapor_before, rtol=tolerance)

    # The members are those of the selected grid cell of a column.
    vapor_before = host.double("vapor")
    state.for_each_column(settle, water=WATER)
    np.testing.assert_array_equal(host.arrays["vapor"][:, -1], 0.0)
    np.testing.assert_array_equal(host.double("vapor")[:, :-1], vapor_before[:, :-1])


@pytest.mark.parametrize("compiled", [False, True])
def test_group_is_used_next_to_the_place_a_function_is_applied_to(compiled: bool) -> None:
    def difference(up: Any, down: Any, flux: Any) -> None:
        # There is no grid cell above the model top or below the surface.
        flux.set((0.0 if up is None else up.total()) - (0.0 if down is None else down.total()))

    def divergence(top: Any, bottom: Any, result: Any) -> None:
        result.set(top.first() - bottom.first())

    host = Host(compiled)
    state = QuacsState(host, {})
    water = np.pad(host.arrays["vapor"] + host.arrays["liquid"], ((0, 0), (1, 1)))
    state.for_each_interface(difference, above(WATER), below(WATER), flux)
    np.testing.assert_allclose(host.arrays["flux"], water[:, 1:] - water[:, :-1], rtol=1e-15)

    state.for_each_cell(divergence, upper(FLUX), lower(FLUX), "result")
    np.testing.assert_allclose(
        host.arrays["result"], np.diff(host.arrays["flux"], axis=1), rtol=1e-15
    )

    with pytest.raises(ValueError, match="'vapor' must be passed with above\\(\\) or below"):
        state.for_each_interface(difference, WATER, WATER, flux)


@pytest.mark.parametrize("compiled", [False, True])
def test_type_of_an_argument_says_which_group_it_is(compiled: bool) -> None:
    def cool(water: Annotated[Any, WATER], result: result) -> None:
        result.set(water.total())

    def difference(
        up: Above[Annotated[Any, WATER]], down: Below[Annotated[Any, WATER]], flux: flux
    ) -> None:
        flux.set((0.0 if up is None else up.total()) - (0.0 if down is None else down.total()))

    def divergence(
        top: Upper[Annotated[Any, FLUX]], bottom: Lower[Annotated[Any, FLUX]], result: result
    ) -> None:
        result.set(top.first() - bottom.first())

    host = Host(compiled)
    state = QuacsState(host, {})
    water = host.arrays["vapor"] + host.arrays["liquid"]
    state.for_each_cell(cool)
    np.testing.assert_allclose(host.arrays["result"], water, rtol=1e-15)

    padded = np.pad(water, ((0, 0), (1, 1)))
    state.for_each_interface(difference)
    np.testing.assert_allclose(host.arrays["flux"], padded[:, 1:] - padded[:, :-1], rtol=1e-15)
    state.for_each_cell(divergence)
    np.testing.assert_allclose(
        host.arrays["result"], np.diff(host.arrays["flux"], axis=1), rtol=1e-15
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_members_can_be_mapped_and_hook_scoped(compiled: bool) -> None:
    group = VariableGroup("condensed", [ice, liquid_grams], {"total": total})

    class Freeze:
        """Sets the ice to twice the liquid water, and the rain to their total."""

        name = "freeze"

        def register_variables(self) -> list[VariableSpec]:
            return [ice.own(), rain.update(), *group.read_only()]

        def run(self, state: QuacsState) -> None:
            def freeze(ice: ice, liquid: liquid_grams) -> None:
                ice.set(2.0 * liquid.get())

            def fall(column: Column, condensed: Any, rain: rain) -> None:
                rain.set(condensed.total())

            state.for_each_cell(freeze)
            state.for_each_column(fall, condensed=group)

    host = Host(compiled)
    runtime = Runtime(host, {"step": [Freeze()]}, MAPPING)
    specs = runtime.register_variables()
    assert {(spec.name, spec.permissions.name) for spec in specs} == {
        ("liquid", "READ_ONLY"),
        ("rain", "UPDATE"),
    }
    runtime.run_hook("step")
    # The liquid water is in g m-3 for the group, and kg m-3 in the host application.
    np.testing.assert_allclose(host.arrays["rain"], 3.0e3 * host.arrays["liquid"][:, 0], rtol=1e-15)


@pytest.mark.parametrize("compiled", [False, True])
def test_member_that_cannot_be_set_is_reported(compiled: bool) -> None:
    def clear(members: Any) -> None:
        members[0].set(0.0)

    def use(group: Any) -> None:
        group.clear()

    host = Host(compiled)
    state = QuacsState(host, variable_map({liquid_grams: Mapped(to_grams, [liquid])}))
    rain_before, liquid_before = host.arrays["rain"].copy(), host.arrays["liquid"].copy()
    # A variable with one value per column cannot be set for every grid cell.
    with pytest.raises(ReadOnlyVariableError):
        state.for_each_cell(use, VariableGroup("fallen", [rain], {"clear": clear}))
    # A mapped variable needs a `write` function to be set.
    with pytest.raises(ReadOnlyVariableError):
        state.for_each_cell(use, VariableGroup("grams", [liquid_grams], {"clear": clear}))
    np.testing.assert_array_equal(host.arrays["rain"], rain_before)
    np.testing.assert_array_equal(host.arrays["liquid"], liquid_before)


def test_groups_with_the_same_methods_share_compiled_code() -> None:
    def halve(water: Any) -> None:
        water.condense(0.5)

    host = Host(True)
    state = QuacsState(host, {})
    swapped = VariableGroup("swapped", [liquid, vapor, efficiency], METHODS)
    vapor_before, liquid_before = host.arrays["vapor"].copy(), host.arrays["liquid"].copy()
    state.for_each_cell(halve, WATER)
    state.for_each_cell(halve, swapped)
    # A quarter of the vapor became liquid, then a quarter of the liquid became vapor.
    liquid_between = liquid_before + 0.25 * vapor_before
    np.testing.assert_allclose(
        host.arrays["vapor"], 0.75 * vapor_before + 0.25 * liquid_between, rtol=1e-14
    )
    np.testing.assert_allclose(host.arrays["liquid"], 0.75 * liquid_between, rtol=1e-14)
    (kernel,) = host._engine._kernels.values()  # type: ignore[union-attr]
    assert len(kernel.signatures) == 1


def test_groups_that_cannot_be_used_are_explained() -> None:
    with pytest.raises(TypeError, match="members of group 'water' must be variable definitions"):
        VariableGroup("water", ["vapor"], METHODS)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Method 'get' of group 'water' cannot have that name"):
        VariableGroup("water", [vapor], {"get": total})
    with pytest.raises(TypeError, match="followed by its own arguments in order"):
        VariableGroup("water", [vapor], {"scale": lambda members, factor=2.0: None})
    with pytest.raises(TypeError, match="must take the members of the group"):
        VariableGroup("water", [vapor], {"scale": lambda: None})


def test_profiler_checks_a_function_that_uses_a_group() -> None:
    class Condense:
        name = "condense"

        def register_variables(self) -> list[VariableSpec]:
            return WATER.update()

        def run(self, state: QuacsState) -> None:
            def cool(water: Any) -> None:
                water.condense(0.2)

            state.for_each_cell(cool, water=WATER)

    ranges = {"vapor": (1.0e-3, 2.0e-2), "liquid": (0.0, 1.0e-3), "efficiency": (0.1, 1.0)}
    report = profile(Condense(), SimpleHost(2, 2, compiled=False), ranges, samples=2)
    assert [(function.name, function.compiles) for function in report.functions] == [("cool", True)]
