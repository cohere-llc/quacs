# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""QUACS Scripting Interface for Chemistry and Aerosols."""

from . import accessors, exceptions, shapes
from .hooks import HookDispatcher
from .host_adapter import HostAdapter
from .local import LocalMemory, LocalVariable
from .parameterization import Parameterization
from .registry import ParameterizationRegistry
from .runtime import Runtime
from .state import QuacsState
from .variables import VariableDefinition, VariableSpec, attach_variables

__version__ = "0.1.0"

__all__ = [
    "HookDispatcher",
    "HostAdapter",
    "LocalMemory",
    "LocalVariable",
    "Parameterization",
    "ParameterizationRegistry",
    "QuacsState",
    "Runtime",
    "VariableDefinition",
    "VariableSpec",
    "accessors",
    "attach_variables",
    "exceptions",
    "shapes",
]
