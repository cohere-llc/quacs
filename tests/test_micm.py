# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of MICM solvers driven through QUACS, against musica's Python API."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

musica = pytest.importorskip("musica")

import musica.mechanism_configuration as mc

from quacs import (
    LocalVariable,
    Mapped,
    PerCell,
    PerDomain,
    QuacsState,
    Runtime,
    VariableSpec,
    define,
)
from quacs.accessors import Column, Variable
from quacs.array_host import ArrayHostAdapter
from quacs.micm import MicmChemistry, MicmColumn, MicmSolveError, MicmSolver, host_species
from quacs.shapes import GridShape
from quacs.variables import Definition, Permissions

NCOLUMNS = 3
NLEVELS = 6  # with blocks of 4, the last block is half used
# MICM moves the concentrations in a solve with an odd number of steps. It takes 9 for this.
TIME_STEP = 60.0
GAS_CONSTANT = 8.31446261815324
SPECIES = ("A", "B", "C")
RATE = "USER.b_to_c"
SOLVER_TYPES = [musica.SolverType.rosenbrock, musica.SolverType.rosenbrock_standard_order]


def mechanism(with_phase: bool = True, third_body: str | None = "M") -> Any:
    """A -> B at a rate that depends on temperature and pressure, B -> C at a rate the
    host gives, and C + M -> A + M, which depends on the air density."""
    a, b, c = (mc.Species(name=name) for name in SPECIES)
    m = mc.Species(name=third_body, is_third_body=True)
    gas = mc.Phase(name="gas", species=[a, b, c, m])
    phase = {"gas_phase": gas} if with_phase else {}
    reactions = [
        mc.Arrhenius(
            name="a_to_b", A=2.0e-3, C=-50.0, E=1.0e-5, reactants=[a], products=[b], **phase
        ),
        mc.UserDefined(name="b_to_c", reactants=[b], products=[c], **phase),
        mc.Arrhenius(name="c_to_a", A=1.0e-4, reactants=[c, m], products=[a, m], **phase),
    ]
    return mc.Mechanism(name="test", species=[a, b, c, m], phases=[gas], reactions=reactions)


def columns() -> dict[str, np.ndarray]:
    """Values for every grid cell of the test domain, by name."""
    rng = np.random.default_rng(0)
    shape = (NCOLUMNS, NLEVELS)
    values = {name: 0.1 + rng.random(shape) for name in SPECIES}
    values[RATE] = 1.0e-3 * (0.5 + rng.random(shape))
    values["temperature"] = 220.0 + 80.0 * rng.random(shape)
    values["pressure"] = 2.0e4 + 8.0e4 * rng.random(shape)
    return values


def air_densities(values: dict[str, np.ndarray]) -> np.ndarray:
    """The air density [mol m-3] of every grid cell of the test domain."""
    density: np.ndarray = values["pressure"] / (GAS_CONSTANT * values["temperature"])
    return density


def with_musica(values: dict[str, np.ndarray], solver_type: Any, solves: int = 1) -> np.ndarray:
    """The species after solving each column with musica's Python API: `[species, column, level]`."""
    micm = musica.MICM(mechanism=mechanism(), solver_type=solver_type)
    state = micm.create_state(NLEVELS)
    result = np.zeros((len(SPECIES), NCOLUMNS, NLEVELS))
    for column in range(NCOLUMNS):
        temperature, pressure = values["temperature"][column], values["pressure"][column]
        air_density = pressure / (GAS_CONSTANT * temperature)
        state.set_conditions(temperature.tolist(), pressure.tolist(), air_density.tolist())
        state.set_concentrations({name: values[name][column].tolist() for name in SPECIES})
        state.set_user_defined_rate_parameters({RATE: values[RATE][column].tolist()})
        for _ in range(solves):
            micm.solve(state, TIME_STEP)
        concentrations = state.get_concentrations()
        for i, name in enumerate(SPECIES):
            result[i, column] = concentrations[name]
    return result


def levels(local: LocalVariable) -> tuple[np.ndarray, np.ndarray]:
    """Where each level of a column is in a local variable's array."""
    level = np.arange(NLEVELS)
    return level // local.block_size, level % local.block_size


def fill(column: MicmColumn, values: dict[str, np.ndarray], index: int) -> None:
    """Fills a MICM column from Python with one column of the test domain."""
    temperature, pressure = values["temperature"][index], values["pressure"][index]
    inputs = {name: column.species[name] for name in SPECIES}
    inputs[RATE] = column.rate_parameters[RATE]
    for name, local in inputs.items():
        local.array[levels(local)] = values[name][index]
    column.temperature.array[levels(column.temperature)] = temperature
    column.pressure.array[levels(column.pressure)] = pressure
    column.air_density.array[levels(column.air_density)] = pressure / (GAS_CONSTANT * temperature)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_solves_from_python_match_musica(solver_type: Any) -> None:
    solver = MicmSolver(mechanism(), solver_type)
    column = solver.column(NLEVELS)
    values = columns()
    memory = column.species["A"].memory
    moved = False
    result = np.zeros((len(SPECIES), NCOLUMNS, NLEVELS))
    for index in range(NCOLUMNS):
        fill(column, values, index)
        before = memory.address
        column.solve(TIME_STEP)
        moved = moved or memory.address != before
        # The second solve starts from concentrations that MICM has moved.
        column.solve(TIME_STEP)
        for i, name in enumerate(SPECIES):
            local = column.species[name]
            result[i, index] = local.array[levels(local)]
    report = column.report()
    column.close()
    solver.close()

    assert moved, "The test needs a solve in which MICM moves the concentrations."
    assert set(solver.species) == set(SPECIES)
    assert solver.rate_parameters == (RATE,)
    assert solver.block_size == (1 if "standard" in str(solver_type) else 4)
    np.testing.assert_array_equal(result, with_musica(values, solver_type, solves=2))
    assert (report.solves, report.failures, report.first_failure) == (2 * NCOLUMNS, 0, None)


class Host(ArrayHostAdapter):
    """A host that holds the test domain, the air density, and the time step."""

    def __init__(self, compiled: bool) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        self.arrays = columns()
        self.arrays["air_density"] = air_densities(self.arrays)
        self.shapes = dict.fromkeys(self.arrays, GridShape.CELL)
        self.arrays["time_step"] = np.array(TIME_STEP)
        self.shapes["time_step"] = GridShape.DOMAIN

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self.shapes

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        self.arrays[spec.name] = np.zeros(self.view_shape(spec.shape))
        self.shapes[spec.name] = spec.shape


def run_chemistry(host: Host, column: MicmColumn) -> None:
    """Solves every column of the host with one `for_each_column` operation."""
    solve = column.solve

    def chemistry(
        cells: Column,
        a: Variable,
        b: Variable,
        c: Variable,
        rate: Variable,
        temperature: Variable,
        pressure: Variable,
        micm_a: Variable,
        micm_b: Variable,
        micm_c: Variable,
        micm_rate: Variable,
        micm_temperature: Variable,
        micm_pressure: Variable,
        micm_air_density: Variable,
        time_step: float,
    ) -> None:
        while True:
            micm_a.set(a.get())
            micm_b.set(b.get())
            micm_c.set(c.get())
            micm_rate.set(rate.get())
            micm_temperature.set(temperature.get())
            micm_pressure.set(pressure.get())
            micm_air_density.set(pressure.get() / (GAS_CONSTANT * temperature.get()))
            if cells.at_model_top():
                break
            cells.step_toward_model_top()
        solve(time_step)
        while True:
            a.set(micm_a.get())
            b.set(micm_b.get())
            c.set(micm_c.get())
            if cells.at_surface():
                break
            cells.step_toward_surface()

    QuacsState(host, {}).for_each_column(
        chemistry,
        *SPECIES,
        RATE,
        "temperature",
        "pressure",
        *(column.species[name] for name in SPECIES),
        column.rate_parameters[RATE],
        column.temperature,
        column.pressure,
        column.air_density,
        TIME_STEP,
    )


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_solve_in_a_column_function_matches_musica(solver_type: Any, compiled: bool) -> None:
    solver = MicmSolver(mechanism(), solver_type)
    column = solver.column(NLEVELS)
    host = Host(compiled)
    run_chemistry(host, column)
    report = column.report()
    column.close()
    solver.close()

    result = np.array([host.arrays[name] for name in SPECIES])
    np.testing.assert_array_equal(result, with_musica(columns(), solver_type))
    assert (report.solves, report.failures) == (NCOLUMNS, 0)


@pytest.mark.parametrize("compiled", [False, True])
def test_solve_that_does_not_converge_is_reported(compiled: bool) -> None:
    solver = MicmSolver(mechanism())
    column = solver.column(NLEVELS)
    host = Host(compiled)
    host.arrays["temperature"][1:, 2] = math.nan
    run_chemistry(host, column)
    report = column.report()
    later = column.report()
    column.close()
    solver.close()

    assert (report.solves, report.failures, report.first_failure) == (NCOLUMNS, 2, 1)
    assert report.message == "NaNDetected"
    assert (later.solves, later.failures, later.first_failure, later.message) == (0, 0, None, "")


def test_mechanism_from_a_configuration_file(tmp_path: Path) -> None:
    path = tmp_path / "mechanism.json"
    path.write_text(json.dumps(mechanism().serialize()))
    from_file, from_python = MicmSolver(path), MicmSolver(mechanism())
    assert from_file.species == from_python.species
    assert from_file.rate_parameters == from_python.rate_parameters
    from_file.close()
    from_python.close()
    with pytest.raises(FileNotFoundError, match="does not exist"):
        MicmSolver(tmp_path / "missing.json")


def test_species_of_a_variable_has_the_properties_its_definition_sets() -> None:
    class ozone(PerCell[float], mc.Species):  # type: ignore[misc]
        units = "mol mol-1"
        molecular_weight_kg_mol = 0.0479982
        absolute_tolerance = 1.0e-12

    class air(PerCell[float], mc.Species):  # type: ignore[misc]
        units = "mol m-3"
        is_third_body = True

    class heavy_ozone(ozone):
        molecular_weight_kg_mol = 0.0499982

    species = host_species(ozone.own())
    assert isinstance(species, mc.Species)
    assert (species.name, species.is_third_body) == ("ozone", False)
    assert (species.molecular_weight_kg_mol, species.absolute_tolerance) == (0.0479982, 1.0e-12)

    third_body = host_species(air.read_only())
    assert (third_body.name, third_body.is_third_body) == ("air", True)
    assert (third_body.molecular_weight_kg_mol, third_body.absolute_tolerance) == (None, None)

    # A definition has the properties of the definition it is derived from.
    derived = host_species(heavy_ozone.update())
    assert (derived.molecular_weight_kg_mol, derived.absolute_tolerance) == (0.0499982, 1.0e-12)

    # The definition need not be a MICM species, and a request need not have a definition.
    plain = host_species(define("b", PerCell[float], units="1", is_third_body=True).own())
    assert (plain.name, plain.is_third_body, plain.molecular_weight_kg_mol) == ("b", True, None)
    direct = host_species(VariableSpec("c", GridShape.CELL, "float", "1", "", Permissions.OWN))
    assert (direct.name, direct.is_third_body, direct.molecular_weight_kg_mol) == ("c", False, None)

    # A third body is not a species of the solver, so no variable is given for it.
    solver = MicmSolver(mechanism(third_body="air"))
    try:
        assert set(solver.species) == set(SPECIES)
    finally:
        solver.close()


def test_mechanism_that_cannot_be_used_is_explained() -> None:
    with pytest.raises(ValueError, match="gas_phase="):
        MicmSolver(mechanism(with_phase=False))
    with pytest.raises(ValueError, match="every species has a name"):
        MicmSolver(mechanism(third_body=None))


def variable(name: str, base: Definition = PerCell[float]) -> Definition:
    return define(name, base, units="", description=f"The test host's '{name}'")


VARIABLES = {
    name: variable(name) for name in (*SPECIES, RATE, "temperature", "pressure", "air_density")
}
ROSENBROCK = musica.SolverType.rosenbrock


def chemistry(**changes: Any) -> MicmChemistry:
    """The test mechanism as a parameterization, for a host that holds concentrations."""
    settings: dict[str, Any] = {
        "species": {name: VARIABLES[name].update() for name in SPECIES},
        "rate_parameters": {RATE: VARIABLES[RATE]},
        "temperature": VARIABLES["temperature"],
        "pressure": VARIABLES["pressure"],
        "air_density": VARIABLES["air_density"],
        "time_step": variable("time_step", PerDomain[float]),
    }
    return MicmChemistry(mechanism(), **{**settings, **changes})


def species_of(values: dict[str, np.ndarray]) -> np.ndarray:
    """The species in a set of values: `[species, column, level]`."""
    return np.array([values[name] for name in SPECIES])


def run(
    host: Host, parameterization: MicmChemistry, steps: int = 1, mapping: Any = None
) -> np.ndarray:
    """Runs a parameterization on a host, as a host application does. Returns the species."""
    runtime = Runtime(host, {"step": [parameterization]}, mapping)
    host.allocate_registered_variables(runtime.register_variables())
    try:
        for _ in range(steps):
            runtime.run_hook("step")
    finally:
        parameterization.close()
    return species_of(host.arrays)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_chemistry_matches_musica(solver_type: Any, compiled: bool) -> None:
    result = run(Host(compiled), chemistry(solver_type=solver_type), steps=2)
    np.testing.assert_array_equal(result, with_musica(columns(), solver_type, solves=2))


SCOPED_RATE = define("scoped_rate", PerCell[float], units="s-1", hook_scoped=True)


class SetRate:
    """Copies the host's rate parameter into a variable that the host does not have."""

    name = "set_rate"

    def register_variables(self) -> list[VariableSpec]:
        return [VARIABLES[RATE].read_only(), SCOPED_RATE.own()]

    def run(self, state: QuacsState) -> None:
        def copy(rate: Variable, scoped: Variable) -> None:
            scoped.set(rate.get())

        state.for_each_cell(copy, VARIABLES[RATE], SCOPED_RATE)


@pytest.mark.parametrize("compiled", [False, True])
def test_rate_parameter_can_be_hook_scoped(compiled: bool) -> None:
    host = Host(compiled)
    parameterization = chemistry(rate_parameters={RATE: SCOPED_RATE})
    runtime = Runtime(host, {"step": [SetRate(), parameterization]})
    host.allocate_registered_variables(runtime.register_variables())
    try:
        for _ in range(2):
            runtime.run_hook("step")
    finally:
        parameterization.close()
    assert "scoped_rate" not in host.arrays
    expected = with_musica(columns(), ROSENBROCK, solves=2)
    np.testing.assert_array_equal(species_of(host.arrays), expected)


@pytest.mark.parametrize("compiled", [False, True])
def test_columns_in_another_order_give_the_same_results(compiled: bool) -> None:
    # Another division of the domain among processes gives the columns in another order.
    order = [2, 0, 1]
    host = Host(compiled)
    for name, array in host.arrays.items():
        if host.shapes[name] is not GridShape.DOMAIN:
            host.arrays[name] = array[order]
    result = run(host, chemistry(), steps=2)
    np.testing.assert_array_equal(result, run(Host(compiled), chemistry(), steps=2)[:, order])


@pytest.mark.parametrize("compiled", [False, True])
def test_mapped_species_give_the_same_chemistry(compiled: bool) -> None:
    def to_concentration(amount: float, density: float, molar_mass: float) -> float:
        return amount * density / molar_mass

    def from_concentration(
        concentration: float, amount: float, density: float, molar_mass: float
    ) -> float:
        return concentration * molar_mass / density

    def from_micromoles(amount: float, per_millimole: float, per_mole: float) -> float:
        return amount / (per_millimole * per_mole)

    def to_micromoles(
        concentration: float, amount: float, per_millimole: float, per_mole: float
    ) -> float:
        return concentration * (per_millimole * per_mole)

    # The host holds A as a mass mixing ratio, B as a molar mixing ratio, and C in umol m-3,
    # under the names that the chemistry uses for their concentrations.
    host = Host(compiled)
    air = host.arrays["air_density"]
    air_mass = host.arrays["air_mass_density"] = 0.029 * air
    host.shapes["air_mass_density"] = GridShape.CELL
    host.arrays["per_millimole"] = np.array(1000.0)
    host.shapes["per_millimole"] = GridShape.DOMAIN
    scales = np.array([0.03 / air_mass, 1.0 / air, np.full_like(air, 1.0e6)])
    for name, scale in zip(SPECIES, scales):
        host.arrays[name] *= scale
    held = {name: variable(name) for name in SPECIES}
    mapping = {
        VARIABLES["A"]: Mapped(
            to_concentration,
            [held["A"], variable("air_mass_density"), 0.03],
            write=from_concentration,
            to=held["A"],
        ),
        VARIABLES["B"]: Mapped(
            to_concentration,
            [held["B"], VARIABLES["air_density"], 1.0],
            write=from_concentration,
            to=held["B"],
        ),
        VARIABLES["C"]: Mapped(
            from_micromoles,
            [held["C"], variable("per_millimole", PerDomain[float]), 1000.0],
            write=to_micromoles,
            to=held["C"],
        ),
    }
    result = run(host, chemistry(), mapping=mapping)
    np.testing.assert_allclose(result, scales * with_musica(columns(), ROSENBROCK), rtol=1e-13)


@pytest.mark.parametrize("compiled", [False, True])
def test_species_permissions_and_a_constant_rate_parameter(compiled: bool) -> None:
    host = Host(compiled)
    del host.arrays["B"], host.shapes["B"]  # the host creates B for the chemistry, as zero
    species = {
        "A": VARIABLES["A"].read_only(),
        "B": VARIABLES["B"].own(),
        "C": VARIABLES["C"].update(),
    }
    result = run(host, chemistry(species=species, rate_parameters={RATE: 1.0e-3}))

    values = columns()
    values["B"][...] = 0.0
    values[RATE][...] = 1.0e-3
    expected = with_musica(values, ROSENBROCK)
    np.testing.assert_array_equal(result[1:], expected[1:])
    # MICM changes A, but the host's A is only read.
    np.testing.assert_array_equal(result[0], values["A"])
    assert (expected[0] != values["A"]).all()


@pytest.mark.parametrize("compiled", [False, True])
def test_columns_that_do_not_converge_are_left_and_reported(compiled: bool) -> None:
    # This solver changes the concentrations of a column before it finds that it has failed.
    solver_type = musica.SolverType.backward_euler

    def host_with_bad_columns() -> Host:
        host = Host(compiled)
        host.arrays["temperature"][1:, 2] = math.nan
        return host

    with pytest.raises(MicmSolveError, match=r"2 of 3 columns.*solve 1 .*NaNDetected"):
        run(host_with_bad_columns(), chemistry(solver_type=solver_type))
    with pytest.warns(RuntimeWarning, match="2 of 3 columns"):
        result = run(host_with_bad_columns(), chemistry(solver_type=solver_type, on_failure="warn"))
    np.testing.assert_array_equal(result[:, 0], with_musica(columns(), solver_type)[:, 0])
    np.testing.assert_array_equal(result[:, 1:], species_of(columns())[:, 1:])


def test_settings_that_do_not_fit_the_mechanism_are_explained() -> None:
    with pytest.raises(ValueError, match=r"nothing is given for \['C'\]"):
        chemistry(species={name: VARIABLES[name].update() for name in "AB"})
    with pytest.raises(ValueError, match=r"the mechanism has no \['USER.other'\]"):
        chemistry(rate_parameters={RATE: 1.0e-3, "USER.other": 1.0})
    with pytest.raises(TypeError, match="requested with"):
        chemistry(species={name: VARIABLES[name] for name in SPECIES})
    banded = define("A", PerCell[float], units="", extra_dimension=2)
    with pytest.raises(ValueError, match="no extra dimension"):
        chemistry(
            species={**{name: VARIABLES[name].update() for name in "BC"}, "A": banded.update()}
        )
    with pytest.raises(ValueError, match="whole domain"):
        chemistry(time_step=VARIABLES["temperature"])
