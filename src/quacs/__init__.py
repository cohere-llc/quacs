# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""QUACS Scripting Interface for Chemistry and Aerosols."""

from . import accessors, exceptions, shapes
from .grouped import VariableGroup
from .hooks import HookDispatcher
from .host_adapter import HostAdapter
from .local import LocalMemory, LocalVariable
from .mapping import Mapped, element
from .parameterization import Parameterization
from .registry import ParameterizationRegistry
from .runtime import Runtime
from .state import QuacsState
from .variables import (
    HOST_SIZED,
    PerCell,
    PerColumn,
    PerDomain,
    PerInterface,
    PerModelTopCell,
    PerSurfaceCell,
    VariableDefinition,
    VariableSpec,
    attach_variables,
    define,
)

__version__ = "0.1.0"

__all__ = [
    "HOST_SIZED",
    "HookDispatcher",
    "HostAdapter",
    "LocalMemory",
    "LocalVariable",
    "Mapped",
    "Parameterization",
    "ParameterizationRegistry",
    "PerCell",
    "PerColumn",
    "PerDomain",
    "PerInterface",
    "PerModelTopCell",
    "PerSurfaceCell",
    "QuacsState",
    "Runtime",
    "VariableDefinition",
    "VariableGroup",
    "VariableSpec",
    "accessors",
    "attach_variables",
    "define",
    "element",
    "exceptions",
    "shapes",
]
