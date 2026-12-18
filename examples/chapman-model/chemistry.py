# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The parameterization that solves the Chapman mechanism with MICM.

QUACS and MUSICA do not depend on each other. This parameterization connects them:

- It builds a MICM solver with the musica package.
- It asks the solver for a state with one grid cell for each level of a column, and
  wraps the memory of that state in QUACS local variables.
- Its column function copies a column of the model into the state, solves it, and
  copies the results back.

The same steps connect QUACS to any solver that can give access to its memory and has a
solve function that takes numbers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

import musica
import numpy as np
import species
import variables
from mechanism import OXYGEN_PHOTOLYSIS, OZONE_PHOTOLYSIS, mechanism
from musica.micm import SolverState, solve_status_function

from quacs import LocalMemory, LocalVariable, QuacsState, attach_variables
from quacs.accessors import Column, Variable

# What the solve function returns for a solve that converged
CONVERGED = int(SolverState.Converged)


@attach_variables(
    [
        species.oxygen.own(),
        species.ozone.own(),
        variables.oxygen_photolysis_rate.read_only(),
        variables.ozone_photolysis_rate.read_only(),
        variables.temperature.read_only(),
        variables.pressure.read_only(),
        variables.air_density.read_only(),
        variables.time_step.read_only(),
    ]
)
class ChapmanChemistry:
    """Advances the oxygen and ozone of every column by one time step.

    `solver_type` is the `musica.SolverType` of the MICM solver.

    The chemistry owns the species, so the model creates them. If MICM does not
    converge for a column, the species of that column are left as they were, and
    `run` raises `RuntimeError` after the other columns are solved.
    """

    name = "chapman"

    def __init__(self, solver_type: Any = musica.SolverType.rosenbrock) -> None:
        self._solver = musica.MICM(mechanism=mechanism, solver_type=solver_type)
        self._nlevels = 0
        self._function: Callable[..., None] | None = None
        self._locals: dict[str, LocalVariable] = {}

    def run(self, state: QuacsState) -> None:
        if self._function is None or self._nlevels != state.nlevels:
            self._prepare(state.nlevels)
        assert self._function is not None
        state.for_each_column(self._function, **self._locals)

        failures = self._locals["failures"].array
        count = int(failures.sum())
        failures[...] = 0
        if count:
            raise RuntimeError(f"MICM did not converge for {count} columns.")

    def _prepare(self, nlevels: int) -> None:
        """Makes the state of the solver for a column, and the function that solves it."""
        # The state must exist for as long as the function is used.
        micm_state = self._micm_state = self._solver.create_state(nlevels)

        # MICM holds the values of each variable in blocks of grid cells: level `k` of
        # variable `i` is at `[k // block_size, i, k % block_size]`. A local variable
        # can be laid out this way.
        concentrations = micm_state.get_concentrations_view()
        species_index = micm_state.get_species_ordering()
        rate_parameters = micm_state.get_user_defined_rate_parameters_view()
        rate_parameter_index = micm_state.get_user_defined_rate_parameters_ordering()
        conditions = micm_state.get_conditions_view()

        # MICM can move the concentrations in a solve. The solve stores their address
        # where QUACS looks for it.
        memory = LocalMemory(concentrations)

        def concentration(micm_species: Any) -> LocalVariable:
            return LocalVariable(concentrations[:, species_index[micm_species.name], :], memory)

        def rate_constant(reaction: str) -> LocalVariable:
            return LocalVariable(rate_parameters[:, rate_parameter_index[f"PHOTO.{reaction}"], :])

        self._locals = {
            "micm_oxygen": concentration(species.O2),
            "micm_ozone": concentration(species.O3),
            "micm_atomic_oxygen": concentration(species.O),
            "micm_oxygen_photolysis": rate_constant(OXYGEN_PHOTOLYSIS),
            "micm_ozone_photolysis": rate_constant(OZONE_PHOTOLYSIS),
            "micm_temperature": LocalVariable(conditions["temperature"]),
            "micm_pressure": LocalVariable(conditions["pressure"]),
            "micm_air_density": LocalVariable(conditions["air_density"]),
            # The number of columns that did not converge, counted at the level that
            # the function has selected when it finds out
            "failures": LocalVariable(np.zeros(nlevels, dtype=np.int64)),
        }

        # A C function that takes the addresses of the solver and the state, the time
        # step, and where to store the address of the concentrations after the solve
        solve = solve_status_function()
        solver_address, state_address = self._solver.address, micm_state.address
        concentrations_slot = memory.slot_address

        def solve_column(
            column: Column,
            oxygen: species.oxygen,
            ozone: species.ozone,
            oxygen_photolysis: variables.oxygen_photolysis_rate,
            ozone_photolysis: variables.ozone_photolysis_rate,
            temperature: variables.temperature,
            pressure: variables.pressure,
            air_density: variables.air_density,
            micm_oxygen: Variable,
            micm_ozone: Variable,
            micm_atomic_oxygen: Variable,
            micm_oxygen_photolysis: Variable,
            micm_ozone_photolysis: Variable,
            micm_temperature: Variable,
            micm_pressure: Variable,
            micm_air_density: Variable,
            failures: Variable,
            time_step: Annotated[float, variables.time_step],
        ) -> None:
            while True:
                micm_oxygen.set(oxygen.get())
                micm_ozone.set(ozone.get())
                # The model does not hold atomic oxygen, so each solve starts without it.
                micm_atomic_oxygen.set(0.0)
                micm_oxygen_photolysis.set(oxygen_photolysis.get())
                micm_ozone_photolysis.set(ozone_photolysis.get())
                micm_temperature.set(temperature.get())
                micm_pressure.set(pressure.get())
                micm_air_density.set(air_density.get())
                if column.at_model_top():
                    break
                column.step_toward_model_top()

            if solve(solver_address, state_address, time_step, concentrations_slot) != CONVERGED:
                failures.set(failures.get() + 1)
                return

            while True:
                oxygen.set(micm_oxygen.get())
                ozone.set(micm_ozone.get())
                if column.at_surface():
                    break
                column.step_toward_surface()

        self._function = solve_column
        self._nlevels = nlevels
