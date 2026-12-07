# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of local variables in column functions."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from quacs import LocalMemory, LocalVariable, QuacsState, VariableSpec
from quacs.accessors import Column, Variable
from quacs.array_host import ArrayHostAdapter
from quacs.shapes import GridShape

NCOLUMNS = 3
NLEVELS = 6
BLOCK_SIZE = 4
NBLOCKS = 2  # enough blocks of 4 for 6 levels
NSPECIES = 3


class Host(ArrayHostAdapter):
    """A host with one float variable and one integer variable, in the standard layout."""

    def __init__(self, compiled: bool) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        cells = np.arange(NCOLUMNS * NLEVELS).reshape(NCOLUMNS, NLEVELS)
        self.arrays: dict[str, np.ndarray] = {
            "amount": 1.0 + cells.astype(np.float32),
            "count": cells.astype(np.int32),
            "result": np.zeros((NCOLUMNS, NLEVELS)),
        }

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return dict.fromkeys(self.arrays, GridShape.CELL)

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        raise NotImplementedError


def new_state(compiled: bool) -> tuple[Host, QuacsState]:
    host = Host(compiled)
    return host, QuacsState(host, {})


def copy_in_and_out(
    column: Column, amount: Variable, local: Variable, result: Variable, scale: float
) -> None:
    """Fills the local variable from the column, then reads it back, scaled, from the top."""
    while True:
        local.set(amount.get())
        if column.at_model_top():
            break
        column.step_toward_model_top()
    while True:
        result.set(scale * local.get())
        if column.at_surface():
            break
        column.step_toward_surface()


def block_memory() -> np.ndarray:
    """Memory in the layout of a solver that keeps values in blocks: `(blocks, species, 4)`."""
    return np.full((NBLOCKS, NSPECIES, BLOCK_SIZE), -1.0)


@pytest.mark.parametrize("compiled", [False, True])
def test_local_variable_in_blocks(compiled: bool) -> None:
    host, state = new_state(compiled)
    memory = block_memory()
    local = LocalVariable(memory[:, 1, :])
    state.for_each_column(copy_in_and_out, "amount", local, "result", 2.0)

    np.testing.assert_array_equal(host.arrays["result"], 2.0 * host.arrays["amount"])
    # The memory holds the last column: level k is at [k // 4, k % 4] of the second species.
    last_column = host.arrays["amount"][-1]
    np.testing.assert_array_equal(memory[0, 1, :], last_column[:4])
    np.testing.assert_array_equal(memory[1, 1, :2], last_column[4:])
    # Nothing else in the memory was touched.
    assert (memory[:, [0, 2], :] == -1.0).all()
    assert (memory[1, 1, 2:] == -1.0).all()


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("block_size", [1, 3])
def test_other_block_sizes(compiled: bool, block_size: int) -> None:
    host, state = new_state(compiled)
    memory = np.zeros(NLEVELS) if block_size == 1 else np.zeros((2, block_size))
    state.for_each_column(copy_in_and_out, "amount", LocalVariable(memory), "result", 1.0)
    np.testing.assert_array_equal(host.arrays["result"], host.arrays["amount"])
    np.testing.assert_array_equal(memory.reshape(-1), host.arrays["amount"][-1])


@pytest.mark.parametrize("compiled", [False, True])
def test_local_variable_follows_memory_that_moves(compiled: bool) -> None:
    host, state = new_state(compiled)
    first, second = block_memory(), block_memory()
    memory = LocalMemory(first)
    local = LocalVariable(first[:, 2, :], memory)
    state.for_each_column(copy_in_and_out, "amount", local, "result", 1.0)
    assert (first[0, 2, :] == host.arrays["amount"][-1, :4]).all()

    memory.move(second.ctypes.data)
    first[...] = -1.0
    host.arrays["result"][...] = 0.0
    state.for_each_column(copy_in_and_out, "amount", local, "result", 1.0)
    np.testing.assert_array_equal(host.arrays["result"], host.arrays["amount"])
    assert (second[0, 2, :] == host.arrays["amount"][-1, :4]).all()
    assert (first == -1.0).all()
    assert np.shares_memory(local.array, second)


@pytest.mark.parametrize("compiled", [False, True])
def test_integer_and_bool_local_variables(compiled: bool) -> None:
    def classify(
        column: Column, count: Variable[int], number: Variable[int], is_even: Variable[bool]
    ) -> None:
        while True:
            number.set(count.get() + 100)
            is_even.set(count.get() % 2 == 0)
            if column.at_model_top():
                break
            column.step_toward_model_top()

    host, state = new_state(compiled)
    numbers = np.zeros((NBLOCKS, BLOCK_SIZE), dtype=np.int64)
    flags = np.zeros(NLEVELS, dtype=np.bool_)
    state.for_each_column(classify, "count", LocalVariable(numbers), LocalVariable(flags))
    last_column = host.arrays["count"][-1]
    np.testing.assert_array_equal(numbers.reshape(-1)[:NLEVELS], last_column + 100)
    np.testing.assert_array_equal(flags, last_column % 2 == 0)


def test_local_variables_are_checked() -> None:
    _, state = new_state(False)
    local = LocalVariable(np.zeros(NLEVELS))

    def set_cell(amount: Variable, local: Variable) -> None:
        local.set(amount.get())

    with pytest.raises(ValueError, match="cannot be passed to for_each_cell"):
        state.for_each_cell(set_cell, "amount", local)
    with pytest.raises(ValueError, match="room for 4 vertical levels, but a column has 6"):
        state.for_each_column(copy_in_and_out, "amount", LocalVariable(np.zeros(4)), "result", 1.0)
    with pytest.raises(ValueError, match="one or two dimensions"):
        LocalVariable(np.zeros((2, 3, 4)))
    with pytest.raises(TypeError, match="cannot hold values of type"):
        LocalVariable(np.zeros(NLEVELS, dtype=np.complex128))
    read_only = np.zeros(NLEVELS)
    read_only.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        LocalVariable(read_only)


@pytest.mark.parametrize("compiled", [False, True])
def test_too_small_local_variable_is_reported(compiled: bool) -> None:
    _, state = new_state(compiled)
    with pytest.raises(ValueError, match="room for 4 vertical levels, but a column has 6"):
        state.for_each_column(
            copy_in_and_out, "amount", LocalVariable(np.zeros((1, 4))), "result", 1.0
        )


def test_function_is_compiled_again_for_variables_of_another_type() -> None:
    def add_one(column: Column, variable: Variable) -> None:
        while True:
            variable.set(variable.get() + 1)
            if column.at_model_top():
                break
            column.step_toward_model_top()

    host, state = new_state(True)
    integers = np.zeros(NLEVELS, dtype=np.int64)
    expected = {name: array + 1 for name, array in host.arrays.items()}
    # A float variable, then an integer one, then local variables of two other kinds.
    for argument in (
        "amount",
        "count",
        "result",
        LocalVariable(np.zeros((2, 3))),
        LocalVariable(integers),
    ):
        state.for_each_column(add_one, argument)
    for name, array in host.arrays.items():
        np.testing.assert_array_equal(array, expected[name])
    np.testing.assert_array_equal(integers, NCOLUMNS)
