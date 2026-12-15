# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Compiles plain Python functions with Numba.

A function that QUACS compiles can call other plain Python functions. Numba asks for
the type of every value that compiled code refers to. When the value is a plain Python
function, QUACS answers with a compiled version of that function. The code that defines
the function does not have to compile it.
"""

from __future__ import annotations

from collections.abc import Callable
from types import FunctionType
from typing import Any

import numba
from numba.core.registry import cpu_target
from numba.core.typing.typeof import Purpose, typeof_impl

# Marks a captured value that is identified by the object itself
_IDENTITY = object()

# Marks a captured function that is one of the functions that capture it
_RECURSION = object()

# The compiled functions, by `function_key`
_compiled: dict[Any, Any] = {}

# The functions that Numba is being asked about, to find if it has its own type for them
_asked_about: list[Callable[..., Any]] = []


def _capture_key(value: Any, enclosing: tuple[Callable[..., Any], ...]) -> Any:
    """Identifies a value that a function captures among the compiled functions.

    A plain Python function is identified by its own key. `enclosing` are the functions
    that capture it, outermost first. Any other value that can be hashed is identified
    by its type and value. A value that cannot be hashed, like a C function, is
    identified by the object itself.
    """
    if isinstance(value, FunctionType):
        for depth, function in enumerate(enclosing):
            if function is value:
                return (_RECURSION, depth)
        return function_key(value, enclosing)
    try:
        hash(value)
    except TypeError:
        return (_IDENTITY, id(value))
    return (type(value), value)


def function_key(
    function: Callable[..., Any], enclosing: tuple[Callable[..., Any], ...] = ()
) -> Any:
    """Identifies the compiled code for a function.

    Functions with the same code, the same global names, and the same captured values
    have the same key. A function that is created again is not compiled again.
    """
    enclosing = (*enclosing, function)
    captured = tuple(
        _capture_key(cell.cell_contents, enclosing) for cell in function.__closure__ or ()
    )
    return (function.__code__, id(function.__globals__), captured)


def value_key(value: Any) -> Any:
    """Identifies a value that compiled code refers to.

    Plain Python functions with the same code and captured values have the same key.
    """
    return _capture_key(value, ())


def compiled(function: Callable[..., Any]) -> Any:
    """The compiled version of a plain Python function."""
    key = function_key(function)
    if key not in _compiled:
        _compiled[key] = numba.njit(function)
    return _compiled[key]


def _has_numba_type(function: Callable[..., Any]) -> bool:
    """Whether Numba has its own type for a function, like a function with an `overload`."""
    _asked_about.append(function)
    try:
        cpu_target.typing_context.resolve_value_type(function)
    except ValueError:
        return False
    finally:
        _asked_about.pop()
    return True


@typeof_impl.register(FunctionType)
def _typeof_function(function: Callable[..., Any], context: Any) -> Any:
    """The Numba type of a plain Python function that compiled code refers to.

    Returning `None` leaves the function to Numba.
    """
    if context.purpose != Purpose.constant:
        return None
    if any(function is asked for asked in _asked_about) or _has_numba_type(function):
        return None
    return numba.typeof(compiled(function))  # type: ignore[no-untyped-call]
