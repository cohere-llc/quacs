# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of functions that call plain Python functions, compiled functions, and C functions."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import types
from collections.abc import Callable, Mapping
from typing import cast

import numba
import numpy as np
import pytest

from quacs import QuacsState, VariableSpec, jit
from quacs.accessors import Variable
from quacs.array_host import ArrayHostAdapter
from quacs.shapes import GridShape

NCOLUMNS = 3
NLEVELS = 4


class Host(ArrayHostAdapter):
    """A host with one variable to read and one to set."""

    def __init__(self, compiled: bool) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        self.arrays: dict[str, np.ndarray] = {
            "source": np.linspace(0.1, 1.0, NCOLUMNS * NLEVELS).reshape(NCOLUMNS, NLEVELS),
            "result": np.zeros((NCOLUMNS, NLEVELS)),
        }

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return dict.fromkeys(self.arrays, GridShape.CELL)

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        raise NotImplementedError


type Helper = Callable[[float], float]


def njit(function: Helper) -> Helper:
    """Compiles a function with Numba. The type says it is called like `function`."""
    return cast("Helper", numba.njit(function))


@njit
def double(value: float) -> float:
    return 2.0 * value


@njit
def triple(value: float) -> float:
    return 3.0 * value


FACTORS = np.array([0.5, 0.25])


def scale(index: int, value: float) -> float:
    """A plain Python function that reads a table of constants."""
    return float(FACTORS[index]) * value


def halve(value: float) -> float:
    """A plain Python function that calls another one."""
    return scale(0, value)


# A module that holds a plain Python function
helpers = types.ModuleType("helpers")
helpers.quarter = lambda value: scale(1, value)  # type: ignore[attr-defined]


def c_cosine() -> Helper:
    """The `cos` function of the C math library."""
    path = ctypes.util.find_library("m")
    if path is None:
        pytest.skip("The C math library was not found.")
    cosine = ctypes.CDLL(path).cos
    cosine.argtypes = [ctypes.c_double]
    cosine.restype = ctypes.c_double
    return cast("Helper", cosine)


def apply(helper: Helper) -> Callable[..., None]:
    """A function that captures `helper`. Every call returns a new function."""

    def kernel(source: Variable, result: Variable) -> None:
        result.set(helper(source.get()))

    return kernel


def generate(helper: Helper) -> Callable[..., None]:
    """A function made from source text that finds `helper` among its global names."""
    namespace: dict[str, object] = {"helper": helper}
    exec("def kernel(source, result):\n    result.set(helper(source.get()))\n", namespace)  # noqa: S102
    kernel: Callable[..., None] = namespace["kernel"]  # type: ignore[assignment]
    return kernel


def run(host: Host, kernel: Callable[..., None]) -> np.ndarray:
    QuacsState(host, {}).for_each_cell(kernel, "source", "result")
    return host.arrays["result"].copy()


@pytest.mark.parametrize("compiled", [False, True])
def test_function_calls_a_compiled_function_and_a_c_function(compiled: bool) -> None:
    cosine = c_cosine()

    def kernel(source: Variable, result: Variable) -> None:
        result.set(double(cosine(source.get())))

    host = Host(compiled)
    np.testing.assert_allclose(run(host, kernel), 2.0 * np.cos(host.arrays["source"]), rtol=1e-15)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("make", [apply, generate])
def test_each_function_calls_its_own_function(
    compiled: bool, make: Callable[[Helper], Callable[..., None]]
) -> None:
    host = Host(compiled)
    source = host.arrays["source"]
    np.testing.assert_array_equal(run(host, make(double)), 2.0 * source)
    np.testing.assert_array_equal(run(host, make(triple)), 3.0 * source)
    np.testing.assert_array_equal(run(host, make(math.sqrt)), np.sqrt(source))
    np.testing.assert_array_equal(run(host, make(halve)), 0.5 * source)
    np.testing.assert_array_equal(run(host, make(double)), 2.0 * source)


def test_function_created_again_is_not_compiled_again() -> None:
    host = Host(True)
    cosine = c_cosine()
    for helper in (double, cosine, double, cosine):
        run(host, apply(helper))
    assert len(host._engine._kernels) == 2  # type: ignore[union-attr]


@pytest.mark.parametrize("compiled", [False, True])
def test_function_calls_plain_python_functions(compiled: bool) -> None:
    def kernel(source: Variable, result: Variable) -> None:
        result.set(halve(source.get()) + helpers.quarter(source.get()))

    host = Host(compiled)
    np.testing.assert_allclose(run(host, kernel), 0.75 * host.arrays["source"], rtol=1e-15)


def test_plain_python_function_created_again_is_not_compiled_again() -> None:
    def shift() -> Helper:
        """A function that captures a number. Every call returns a new function."""
        offset = 1.0
        return lambda value: value + offset

    host = Host(True)
    source = host.arrays["source"]
    np.testing.assert_array_equal(run(host, apply(shift())), source + 1.0)
    helpers_compiled = len(jit._compiled)
    for _ in range(2):
        np.testing.assert_array_equal(run(host, apply(shift())), source + 1.0)
    assert len(host._engine._kernels) == 1  # type: ignore[union-attr]
    assert len(jit._compiled) == helpers_compiled


@pytest.mark.parametrize("compiled", [False, True])
def test_function_calls_a_recursive_plain_python_function(compiled: bool) -> None:
    def power(value: float, exponent: int) -> float:
        return 1.0 if exponent == 0 else value * power(value, exponent - 1)

    def kernel(source: Variable, result: Variable) -> None:
        result.set(power(source.get(), 3))

    host = Host(compiled)
    np.testing.assert_allclose(run(host, kernel), host.arrays["source"] ** 3, rtol=1e-15)
