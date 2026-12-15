# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Hook dispatch

Maps a string label (e.g., "step A") to an ordered list of parameterizations to run and
executes them.

The set of mappings between host hook labels and ordered lists of parameterizations allows
parameterizations to be run in specified orders at each point in the host application code
that allows transfer of control to QUACS.

If, for example, a host application runs the dispatcher at two points in a single timestep:
before and after physics, the hook labels could be "before physics" and "after physics".

As these mappings are host-specifiec, they are maintained as part of the host's QUACS
configuration.

A hook is also the lifetime of a hook-scoped variable. The dispatcher holds the memory
of those variables, clears it when a hook starts unless the variable was defined with
`clear_at_hook_start = False`, and checks that every hook sets a hook-scoped variable
before it uses it.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping

from quacs.exceptions import HookScopeError, UnknownHookLabelError, UnknownParameterizationError
from quacs.hook_scoped import HookScopedMemory
from quacs.host_adapter import HostAdapter
from quacs.mapped import VariableMap
from quacs.parameterization import Parameterization
from quacs.registry import ParameterizationRegistry
from quacs.state import QuacsState
from quacs.variables import Permissions, VariableSpec, requested_variables


class HookDispatcher:
    def __init__(
        self,
        registry: ParameterizationRegistry,
        hooks: dict[str, list[Parameterization]],
    ) -> None:
        """
        Args:
            registry: the populated ParameterizationRegistry to resolve names against
            hooks: mapping of hook label -> ordered list of parameterization names
                to run when that label fires.
        """
        for label, params in hooks.items():
            _check_params(label, params)
        for param in itertools.chain(*hooks.values()):
            if param.name not in registry:
                raise UnknownParameterizationError(param.name)
        self._hooks = {
            hook_label: [registry[registry_entry.name] for registry_entry in hooks[hook_label]]
            for hook_label in hooks
        }
        owners = {
            spec.name: param.name
            for param in itertools.chain(*self._hooks.values())
            for spec in _requests(param)
            if spec.permissions is Permissions.OWN
        }
        self._hook_scoped = {
            label: _check_hook_scoped(label, params, owners)
            for label, params in self._hooks.items()
        }
        self._memory = HookScopedMemory()

    def run(self, label: str, host_adapter: HostAdapter, mapping: VariableMap) -> None:
        """Run every parameterization for `label`, in order.

        `mapping` says how the host application provides the variables that it does not
        hold under the names the parameterizations use.

        The hook-scoped variables of the hook are zero or `False` when it starts, unless
        the variable was defined with `clear_at_hook_start = False`.
        """
        if label not in self._hooks:
            raise UnknownHookLabelError(label)
        hook_scoped = self._memory.start(
            self._hook_scoped[label], host_adapter.ncolumns, host_adapter.nlevels
        )
        state = QuacsState(host_adapter, mapping, hook_scoped)
        for param in self._hooks[label]:
            param.run(state)

    @property
    def labels(self) -> list[str]:
        """All hook labels with at least one parameterization configured."""
        return [label for label, params in self._hooks.items() if len(params) > 0]


def _requests(param: Parameterization) -> list[VariableSpec]:
    """The hook-scoped variables that a parameterization requests."""
    return [spec for spec in requested_variables(param) if spec.hook_scoped]


def _check_hook_scoped(
    label: str, params: list[Parameterization], owners: Mapping[str, str]
) -> list[VariableSpec]:
    """Returns the hook-scoped variables that a hook uses.

    `owners` gives the name of the parameterization that owns each hook-scoped variable
    of the run.

    Raises `HookScopeError` if a parameterization requests a hook-scoped variable that
    no earlier parameterization of the hook owns: the variable would have no values.
    """
    owned: dict[str, VariableSpec] = {}
    for param in params:
        requests = _requests(param)
        for spec in requests:
            if spec.permissions is Permissions.OWN:
                owned.setdefault(spec.name, spec)
        for spec in requests:
            if spec.name in owned:
                continue
            problem = (
                f"Hook '{label}' runs '{param.name}', which uses the hook-scoped variable "
                f"'{spec.name}'"
            )
            owner = owners.get(spec.name)
            if owner is None:
                raise HookScopeError(
                    f"{problem}, but no parameterization owns that variable. The "
                    f"parameterization that sets it must request it with `own()`."
                )
            if any(later.name == owner for later in params):
                raise HookScopeError(
                    f"{problem}, before '{owner}', which sets it. Put '{owner}' first."
                )
            raise HookScopeError(
                f"{problem}, but not '{owner}', which sets it. A hook-scoped variable "
                f"only has values in the hooks that run its owner: add '{owner}' to the "
                f"hook, before '{param.name}'."
            )
    return list(owned.values())


def _check_params(label: str, params: object) -> None:
    """Check that a hook is given a list of parameterizations."""
    if not isinstance(params, (list, tuple)):
        raise TypeError(
            f"Hook '{label}' must be given a list of parameterizations, not {params!r}."
        )
    for param in params:
        if isinstance(param, Parameterization):
            continue
        cls = param if isinstance(param, type) else type(param)
        raise TypeError(
            f"Hook '{label}' lists a `{cls.__name__}`, but a hook lists parameterizations."
        )
