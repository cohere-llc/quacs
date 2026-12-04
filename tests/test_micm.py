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

from quacs import LocalVariable, QuacsState, VariableSpec
from quacs.accessors import Column, Variable
from quacs.array_host import ArrayHostAdapter
from quacs.micm import MicmColumn, MicmSolver
from quacs.shapes import GridShape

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
    """A host that holds the test domain."""

    def __init__(self, compiled: bool) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        self.arrays = columns()

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return dict.fromkeys(self.arrays, GridShape.CELL)

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        raise NotImplementedError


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


def test_mechanism_that_cannot_be_used_is_explained() -> None:
    with pytest.raises(ValueError, match="gas_phase="):
        MicmSolver(mechanism(with_phase=False))
    with pytest.raises(ValueError, match="every species has a name"):
        MicmSolver(mechanism(third_body=None))
