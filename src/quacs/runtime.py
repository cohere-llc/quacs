# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Top-level QUACS API for host application runtime requests."""

from __future__ import annotations

from quacs.hooks import HookDispatcher
from quacs.host_adapter import HostAdapter
from quacs.mapping import VariableMapping, variable_map
from quacs.parameterization import Parameterization
from quacs.registry import ParameterizationRegistry
from quacs.variables import VariableSpec


class Runtime:
    """Runs a set of parameterizations on a host application.

    `hooks` gives the names of the parameterizations to run for each hook label, in order.

    `mapping` says how the host application provides each variable that it does not
    hold under the name the parameterizations use. The value for a variable definition
    is the host application's name for the variable, or a `Mapped` that calculates the
    value from the host application's variables.
    """

    def __init__(
        self,
        host_adapter: HostAdapter,
        hooks: dict[str, list[Parameterization]],
        mapping: VariableMapping | None = None,
    ) -> None:
        self._host_adapter = host_adapter
        self._mapping = variable_map(mapping)
        self._registry = ParameterizationRegistry()
        params = {param.name: param for param_set in hooks.values() for param in param_set}
        for param in params.values():
            self._registry.register(param)
        self._dispatcher = HookDispatcher(self._registry, hooks)

    def register_variables(self) -> list[VariableSpec]:
        """Returns a list of host variables to register or locate.

        Hook-scoped variables are excluded from the list. So are mapped variables: the
        variables they are calculated from are listed in their place.
        """
        return self._registry.collect_variable_specs(self._mapping)

    def run_hook(self, label: str) -> None:
        self._dispatcher.run(label, self._host_adapter, self._mapping)
