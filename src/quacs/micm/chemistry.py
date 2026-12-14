# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""A parameterization that solves gas-phase chemistry with MICM."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import musica
from musica.mechanism_configuration import Mechanism
from musica.mechanism_configuration import Species as MicmSpecies

from quacs.accessors import Argument
from quacs.local import LocalVariable
from quacs.micm.conversion import Conversion, ConversionInput, _is_number
from quacs.micm.solver import MicmColumn, MicmSolver
from quacs.shapes import GridShape
from quacs.state import QuacsState
from quacs.variables import (
    Definition,
    Permissions,
    VariableDefinition,
    VariableSpec,
    is_definition,
)


class MicmSolveError(RuntimeError):
    """MICM did not converge for one or more columns."""


class _ColumnFunction:
    """Builds the function that `MicmChemistry` passes to `for_each_column`.

    The function is written as source text, with one line per transfered value.

    `parameters`: names of the function's arguments
    `arguments`: what gets passed to `for_each_column`
    `namespace`: names of functions and constants called in the function
    """

    def __init__(self) -> None:
        self.parameters: list[str] = []
        self.arguments: list[Argument] = []
        self.namespace: dict[str, Any] = {}
        self._host_variables: dict[str, str] = {}
        self._functions: dict[int, str] = {}

    def host(self, definition: Definition | VariableSpec) -> str:
        """The name of the argument for a host variable."""
        if definition.name not in self._host_variables:
            self._host_variables[definition.name] = self._argument("host", definition.name)
        return self._host_variables[definition.name]

    def micm(self, local: LocalVariable) -> str:
        """The name of the argument for part of MICM's memory."""
        return self._argument("micm", local)

    def value(self, quantity: ConversionInput, species: str = "") -> str:
        """The text that gives the value of a variable or a constant for a grid cell."""
        if is_definition(quantity):
            # A variable with one value for the whole domain is passed as a number.
            suffix = "" if quantity.shape is GridShape.DOMAIN else ".get()"
            return self.host(quantity) + suffix
        return self._name(
            "constant", float(quantity[species] if isinstance(quantity, Mapping) else quantity)
        )

    def function(self, function: Callable[..., float]) -> str:
        """The name of a function that the text calls."""
        if id(function) not in self._functions:
            self._functions[id(function)] = self._name("function", function)
        return self._functions[id(function)]

    def build(self, copy_in: list[str], copy_out: list[str], solve: Callable[[float], bool]) -> Any:
        """Returns the function for the lines that copy a grid cell in and out."""
        self.namespace["solve"] = solve
        lines = [
            f"def micm_column(column, {', '.join(self.parameters)}, time_step):",
            "    while True:",
            *(f"        {line}" for line in copy_in),
            "        if column.at_model_top():",
            "            break",
            "        column.step_toward_model_top()",
        ]
        if copy_out:
            # A column that does not converge is left as it was.
            lines += [
                "    if solve(time_step):",
                "        while True:",
                *(f"            {line}" for line in copy_out),
                "            if column.at_surface():",
                "                break",
                "            column.step_toward_surface()",
            ]
        else:
            lines.append("    solve(time_step)")
        exec("\n".join(lines) + "\n", self.namespace)  # noqa: S102
        return self.namespace["micm_column"]

    def _argument(self, kind: str, argument: Argument) -> str:
        name = f"{kind}_{len(self.parameters)}"
        self.parameters.append(name)
        self.arguments.append(argument)
        return name

    def _name(self, kind: str, value: Any) -> str:
        name = f"{kind}_{len(self.namespace)}"
        self.namespace[name] = value
        return name


def _check_names(kind: str, given: Mapping[str, Any], expected: tuple[str, ...]) -> None:
    """Checks that something is given for every species or rate parameter of a mechanism."""
    missing = [name for name in expected if name not in given]
    unknown = [name for name in given if name not in expected]
    if missing or unknown:
        problems = []
        if missing:
            problems.append(f"nothing is given for {missing}")
        if unknown:
            problems.append(f"the mechanism has no {unknown}")
        raise ValueError(
            f"`{kind}` must have one entry for each of the mechanism's {expected}: "
            f"{' and '.join(problems)}."
        )


def _check_input(role: str, definition: Any) -> None:
    """Checks that a variable can give a value for every grid cell of a column."""
    if not is_definition(definition):
        raise TypeError(f"{role} must be a VariableDefinition, not {definition!r}.")
    if (
        definition.shape is GridShape.INTERFACE
        or definition.dtype != "float"
        or definition.extra_dimension is not None
    ):
        raise ValueError(
            f"{role} cannot be variable '{definition.name}': it must be a float variable, "
            f"and cannot have one value per interface or an extra dimension."
        )


# The properties of a MICM species that the definition of a variable can set.
_SPECIES_PROPERTIES = ("absolute_tolerance", "is_third_body", "molecular_weight_kg_mol")


def _defined_properties(definition: Definition | None) -> dict[str, Any]:
    """The properties of a MICM species that a variable definition sets."""
    properties: dict[str, Any] = {}
    if definition is None:
        return properties
    for cls in definition.__mro__:
        if not issubclass(cls, VariableDefinition):
            continue
        for name in _SPECIES_PROPERTIES:
            if name in vars(cls):
                properties.setdefault(name, vars(cls)[name])
    return properties


def host_species(variable: VariableSpec) -> MicmSpecies:
    """Returns a MICM species usable in mechanism definitions from a QUACS variable specification.

    The species has the name of the variable, and the `absolute_tolerance`,
    `is_third_body` and `molecular_weight_kg_mol` that the definition of the variable
    sets. A property that the definition does not set is left as MICM has it.

    A third-body species is not a species of the solver: MICM takes its amount from
    `air_density`. Do not give `MicmChemistry` a variable for it.
    """
    return MicmSpecies(name=variable.name, **_defined_properties(variable.definition))


class MicmChemistry:
    """Gas-phase chemistry solved by MICM, with one solve per column.

    `mechanism` and `solver_type` are as for `MicmSolver`.

    Any species included in mechanism that inherits from `PerCell[float]` is registered with
    the host-model as "owned" by the MICM chemistry parameterization. Inheritence from shapes
    and types other than `PerCell[float]` is not allowed.

    The variable permissions are used to determine how MICM interacts with them:
    - `variable.update()`: chemistry advances a pre-existing variable
    - `variable.own()`: chemistry advances a variable created by the host application for MICM
    - `variable.read_only()`: chemistry starts from the variable's value, but does not overwrite it
                             with the results

    Variables owned by MICM still need to be separately initialized.

    `rate_parameters` gives a variable or constant for each user-defined rate parameter in the
    mechanism by name (e.g., `"PHOTO.jo2"`).

    `temperature` [K], `pressure` [Pa], and `air_density` [mol m-3] are variables.
    `time_step` [s] is a variable with one value for the whole domain, or a number.

    `conversion` provides a conversion algorithm to apply to all species.
    `conversions` overrides the common conversion with a specialized algorithm for individual species

    `on_failure` specifies what happens on a convergence failure:
    - `"error"`: raises `MicmSolveError`
    - `"warn"`: issues a `RuntimeWarning`

    On any convergence failure, species amounts are left at their initial values.

    `name` is the name to use in the hook configurations.
    """

    def __init__(
        self,
        mechanism: Mechanism | str | Path,
        *,
        species: Mapping[str, VariableSpec],
        temperature: Definition,
        pressure: Definition,
        air_density: Definition,
        time_step: Definition | float,
        conversion: Conversion,
        rate_parameters: Mapping[str, Definition | float] | None = None,
        conversions: Mapping[str, Conversion] | None = None,
        solver_type: Any = musica.SolverType.rosenbrock,
        on_failure: Literal["error", "warn"] = "error",
        name: str = "micm",
    ) -> None:
        if on_failure not in ("error", "warn"):
            raise ValueError(f"`on_failure` must be 'error' or 'warn', not {on_failure!r}.")
        self.name = name
        self._on_failure = on_failure
        self._conditions = (temperature, pressure, air_density)
        self._time_step = time_step
        self._rate_parameters = dict(rate_parameters or {})
        self._column: MicmColumn | None = None
        self._nlevels = 0
        self._function: Callable[..., None] | None = None
        self._arguments: list[Argument] = []
        self._solver = MicmSolver(mechanism, solver_type)
        try:
            # In MICM's order, so that the generated function follows MICM's memory.
            _check_names("species", species or {}, self._solver.species)
            self._species = {name: species[name] for name in self._solver.species}
            self._conversions = {
                name: (conversions or {}).get(name, conversion)
                for name, spec in self._species.items()
                if spec is not None
            }
            self._check(conversions or {})
        except Exception:
            self._solver.close()
            raise

    def register_variables(self) -> list[VariableSpec]:
        requests = {spec.name: spec for spec in self._species.values() if spec is not None}
        inputs: list[Any] = [*self._conditions, self._time_step, *self._rate_parameters.values()]
        for conversion in self._conversions.values():
            inputs += conversion.inputs
        for quantity in inputs:
            if is_definition(quantity):
                requests.setdefault(quantity.name, quantity.read_only())
        return list(requests.values())

    def run(self, state: QuacsState) -> None:
        """Advances the chemistry of every column by one time step."""
        if self._column is None or self._nlevels != state.nlevels:
            self._prepare(state.nlevels)
        assert self._column is not None
        assert self._function is not None
        state.for_each_column(self._function, *self._arguments)
        report = self._column.report()
        if report.failures:
            message = (
                f"MICM did not converge for {report.failures} of {report.solves} columns in "
                f"'{self.name}'. The first was solve {report.first_failure} of the "
                f"operation, counted from 0: {report.message}. The species of those "
                f"columns were left as they were."
            )
            if self._on_failure == "error":
                raise MicmSolveError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    def close(self) -> None:
        """Frees the solver and its memory."""
        if self._column is not None:
            self._column.close()
            self._column = None
        self._solver.close()

    def _check(self, conversions: Mapping[str, Conversion]) -> None:
        _check_names("rate_parameters", self._rate_parameters, self._solver.rate_parameters)
        if unknown := [name for name in conversions if name not in self._species]:
            raise ValueError(f"`conversions` names {unknown}, which the mechanism does not have.")
        variables: dict[str, str] = {}
        for name, spec in self._species.items():
            if spec is None:
                continue
            if not isinstance(spec, VariableSpec):
                raise TypeError(
                    f"Species '{name}' needs a variable requested with `update()`, `own()` or "
                    f"`read_only()`, not {spec!r}."
                )
            if (
                spec.shape is not GridShape.CELL
                or spec.dtype != "float"
                or spec.extra_dimension is not None
            ):
                raise ValueError(
                    f"Species '{name}' cannot be variable '{spec.name}': a species needs a "
                    f"float variable with one value per grid cell, and no extra dimension."
                )
            if variables.setdefault(spec.name, name) != name:
                raise ValueError(
                    f"Variable '{spec.name}' is given for two species: '{variables[spec.name]}' "
                    f"and '{name}'."
                )
            conversion = self._conversions[name]
            if not isinstance(conversion, Conversion):
                raise TypeError(f"Species '{name}' needs a Conversion, not {conversion!r}.")
            for quantity in conversion.inputs:
                if is_definition(quantity):
                    _check_input(f"A conversion input for species '{name}'", quantity)
                elif isinstance(quantity, Mapping) and name not in quantity:
                    raise ValueError(
                        f"A conversion for species '{name}' has an input with no value "
                        f"for it. It has values for {list(quantity)}."
                    )
        for role, definition in zip(("temperature", "pressure", "air_density"), self._conditions):
            _check_input(f"`{role}`", definition)
        for name, quantity in self._rate_parameters.items():
            if not _is_number(quantity):
                _check_input(f"Rate parameter '{name}'", quantity)
        if not _is_number(self._time_step) and (
            not is_definition(self._time_step)
            or self._time_step.shape is not GridShape.DOMAIN
            or self._time_step.dtype != "float"
        ):
            raise ValueError(
                f"`time_step` must be a number, or a float variable with one value for the "
                f"whole domain, not {self._time_step!r}."
            )

    def _prepare(self, nlevels: int) -> None:
        """Creates MICM's memory for a column, and the function that solves a column."""
        if self._column is not None:
            self._column.close()
        column = self._column = self._solver.column(nlevels)
        self._nlevels = nlevels
        function = _ColumnFunction()
        copy_in, copy_out = [], []
        locals_ = (column.temperature, column.pressure, column.air_density)
        for local, definition in zip(locals_, self._conditions):
            copy_in.append(f"{function.micm(local)}.set({function.value(definition)})")
        for name, quantity in self._rate_parameters.items():
            local = column.rate_parameters[name]
            if is_definition(quantity):
                copy_in.append(f"{function.micm(local)}.set({function.value(quantity)})")
            else:
                # MICM does not change a rate parameter, so a constant is set once.
                local.array[...] = quantity
        for name, spec in self._species.items():
            micm = function.micm(column.species[name])
            if spec is None:
                # reset untracked species prior to solving
                copy_in.append(f"{micm}.set(0.0)")
                continue
            conversion = self._conversions[name]
            inputs = "".join(
                f", {function.value(quantity, name)}" for quantity in conversion.inputs
            )
            host = function.host(spec)
            to_micm = function.function(conversion.to_micm)
            copy_in.append(f"{micm}.set({to_micm}({host}.get(){inputs}))")
            if spec.permissions is not Permissions.READ_ONLY:
                from_micm = function.function(conversion.from_micm)
                copy_out.append(f"{host}.set({from_micm}({micm}.get(){inputs}))")
        self._function = function.build(copy_in, copy_out, column.solve)
        time_step = self._time_step
        self._arguments = [
            *function.arguments,
            time_step.name if is_definition(time_step) else float(time_step),
        ]
