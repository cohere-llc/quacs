# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Aggregates and validates registered Parameterizations and their VariableSpecs."""

from __future__ import annotations

import dataclasses
import itertools

from quacs.exceptions import NameConflictError, OverwriteVariableError, ReadOnlyVariableError
from quacs.mapped import READ_ONLY_REASON, Sources, VariableMap
from quacs.parameterization import Parameterization
from quacs.shapes import GridShape
from quacs.variables import (
    HOST_SIZED,
    Permissions,
    VariableSpec,
    check_extra_dimension,
    requested_variables,
)


class ParameterizationRegistry:
    """Holds all configured Parameterization instances for a run."""

    def __init__(self) -> None:
        self._parameterizations: dict[str, Parameterization] = {}
        self._owned_variables: dict[str, VariableSpec] = {}
        self._accessed_variables: dict[str, VariableSpec] = {}
        self._requests: dict[str, list[VariableSpec]] = {}

    def register(self, parameterization: Parameterization) -> None:
        """Add a parameterization.

        Parameterizations must have unique names.
        """
        if isinstance(parameterization, type):
            raise TypeError(
                f"`{parameterization.__name__}` is a class. Use an instance of it: "
                f"`{parameterization.__name__}()`."
            )
        if parameterization.name in self._parameterizations:
            raise NameConflictError(
                f"Multiple parameterizations with the name '{parameterization.name}'"
            )
        vars = requested_variables(parameterization)
        for var in vars:
            if var.shape == GridShape.DOMAIN and var.permissions is not Permissions.READ_ONLY:
                raise ReadOnlyVariableError(
                    var.name,
                    "it has one value for the whole domain, which only the host application "
                    "can set. Register it as READ_ONLY.",
                )
            if var.transported and (
                var.permissions is not Permissions.OWN
                or var.shape is not GridShape.CELL
                or var.dtype != "float"
            ):
                raise ValueError(
                    f"Variable '{var.name}' cannot be transported. Only a float variable "
                    f"with one value per grid cell can be, and only its owner can request it."
                )
            if var.hook_scoped and (var.shape is GridShape.DOMAIN or var.transported):
                raise ValueError(
                    f"Variable '{var.name}' cannot be hook-scoped. A hook-scoped variable "
                    f"cannot have one value for the whole domain, and cannot be transported."
                )
            check_extra_dimension(
                var.name,
                var.shape,
                var.extra_dimension,
                transported=var.transported,
                hook_scoped=var.hook_scoped,
                owned=var.permissions is Permissions.OWN,
            )
            var = dataclasses.replace(var, requested_by=parameterization.name)
            if var.name in self._requests and len(self._requests[var.name]) > 0:
                prior = self._requests[var.name][0]
                if _definition(prior) != _definition(var):
                    raise ValueError(
                        f"Variable '{var.name}' is defined differently by '{prior.requested_by}' "
                        f"({', '.join(_definition(prior))}) and "
                        f"'{var.requested_by}' ({', '.join(_definition(var))})."
                    )
                self._requests[var.name].append(var)
            else:
                self._requests[var.name] = [var]
            if var.permissions == Permissions.OWN:
                if var.name in self._owned_variables:
                    raise OverwriteVariableError(
                        var.name,
                        [
                            self._owned_variables[var.name].requested_by or "unknown",
                            parameterization.name,
                        ],
                    )
                self._owned_variables[var.name] = var
            else:
                self._accessed_variables[var.name] = var
        self._parameterizations[parameterization.name] = parameterization

    def get(self, name: str) -> Parameterization:
        """Look up a parameterization by name."""
        if not (param := self._parameterizations.get(name)):
            raise KeyError(f"Parameterization '{name}' not registered.")
        return param

    def __getitem__(self, name: str) -> Parameterization:
        return self.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._parameterizations

    def collect_variable_specs(
        self, mapping: VariableMap | None = None, hook_scoped: bool = False
    ) -> list[VariableSpec]:
        """Collect and validate Parameterization VariableSpecs.

        `mapping` says how the host application provides the variables that it does not
        hold under the names the parameterizations use.

        Variables must have exactly one owner. Variables can be owned either by the host application
        (pre-existing variables) or a parameterization (registered with `OWN` permissions)

        The variables that the host application must have or create are returned, by the
        host application's names. A mapped variable is not one of them. The variables it
        is calculated from are returned in its place, and the variable its value is
        stored in, if a parameterization sets it.

        With `hook_scoped=True`, the hook-scoped variables are returned in their place.
        The host application does not have those, so `mapping` cannot have them.
        """
        mapping = VariableMap() if mapping is None else mapping
        variables = list(
            itertools.chain(self._owned_variables.values(), self._accessed_variables.values())
        )
        if in_mapping := sorted(
            {
                var.name
                for var in variables
                if var.hook_scoped and (var.name in mapping.names or var.name in mapping.mapped)
            }
        ):
            raise ValueError(
                f"`mapping` has hook-scoped variables, which the host application does not "
                f"have: {', '.join(in_mapping)}."
            )
        specs: dict[tuple[str, Permissions], VariableSpec] = {}
        for var in variables:
            if var.hook_scoped is not hook_scoped:
                continue
            sources = mapping.sources.get(var.name)
            if sources is None:
                host = [dataclasses.replace(var, name=mapping.host_name(var.name))]
            else:
                host = _host_specs(max(self._requests[var.name], key=_strength), sources)
            for spec in host:
                specs.setdefault((spec.name, spec.permissions), spec)
        return list(specs.values())


def _strength(var: VariableSpec) -> int:
    return {Permissions.READ_ONLY: 0, Permissions.UPDATE: 1, Permissions.OWN: 2}[var.permissions]


def _host_specs(var: VariableSpec, sources: Sources) -> list[VariableSpec]:
    """The variables of the host application behind a request for a mapped variable.

    `var` is the request with the strongest permissions.
    """
    specs = [
        dataclasses.replace(definition.read_only(), name=name, requested_by=var.requested_by)
        for definition, name in sources.reads
    ]
    if var.permissions is Permissions.READ_ONLY:
        return specs
    if sources.target is None:
        request = "own()" if var.permissions is Permissions.OWN else "update()"
        raise ReadOnlyVariableError(
            var.name, f"'{var.requested_by}' requests it with {request}, but {READ_ONLY_REASON}"
        )
    definition, name = sources.target
    target = definition._request(var.permissions)
    transported = target.transported or var.transported
    if transported and (target.shape is not GridShape.CELL or target.dtype != "float"):
        raise ValueError(
            f"Variable '{var.name}' is transported, but its mapping stores it in '{name}', "
            f"which cannot be transported. Only a float variable with one value per grid "
            f"cell can be."
        )
    specs.append(
        dataclasses.replace(
            target, name=name, requested_by=var.requested_by, transported=transported
        )
    )
    return specs


def _definition(var: VariableSpec) -> tuple[str, ...]:
    """The parts of a request that every request for the same variable must agree on."""
    scope: tuple[str, ...] = ()
    if var.hook_scoped:
        scope = ("hook-scoped",) if var.clear_at_hook_start else ("hook-scoped", "not cleared")
    extra: tuple[str, ...] = ()
    if var.extra_dimension == HOST_SIZED:
        extra = ("extra dimension sized by the host application",)
    elif var.extra_dimension is not None:
        extra = (f"extra dimension of {var.extra_dimension}",)
    return (var.shape.name, var.dtype, var.units, *extra, *scope)
