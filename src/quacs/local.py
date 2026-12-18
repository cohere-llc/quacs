# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Local variables: memory that a parameterization owns, for use in column functions.

Used to allow access to local gridded data within QUACS grid iterators. The local data
may or may not be layed out in memory like host model state data.

Prototype Note: The Chapman example uses this for the state of a MICM solver, but it
may be useful for things like gridded emissions data. The restriction to column-sized
data may need to be rethought if that is the case.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The kinds of NumPy data types a local variable can hold: float, integer, and bool.
_KINDS = "fiub"


class _Description:
    """Describes memory to NumPy for creating views."""

    def __init__(
        self,
        address: int,
        dtype: np.dtype[Any],
        shape: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> None:
        self.__array_interface__ = {
            "version": 3,
            "data": (address, False),
            "typestr": dtype.str,
            "shape": shape,
            "strides": strides,
        }


def _address(array: np.ndarray) -> int:
    """Location of the first element of an array in memory."""
    address: int = array.__array_interface__["data"][0]
    return address


class LocalMemory:
    """A block of memory owned by a parameterization.

    Local variables use instances of this class to locate their data in memory.
    This allows the address to change when the data moves, but still provide
    access to the data to the local variable.

    `array` is the block in its current location in memory.
    `move` gives the block a new address. Compiled code can move the block by
    storing the new address, as a 64-bit int, at `slot_address`.

    The parameterization must keep the memory valid for as long as local
    variables that use it are passed to `for_each_column`.
    """

    def __init__(self, array: np.ndarray) -> None:
        self._array = array
        self._slot = np.array([_address(array)], dtype=np.int64)

    @property
    def address(self) -> int:
        """Current location of the block."""
        return int(self._slot[0])

    @property
    def slot_address(self) -> int:
        """Memory location of the block's current address.

        Used by compiled code that moves the block.
        """
        return int(self._slot.ctypes.data)

    def move(self, address: int) -> None:
        """Tells QUACS that the block is now at `address`."""
        if address <= 0:
            raise ValueError(f"A block of memory cannot be stored at {address}.")
        self._slot[0] = address


class LocalVariable:
    """A variable in memory that a parameterization owns, with one value per
    vertical level.

    Local variables can be passed to `for_each_column` in place of a variable
    name. The function receives a `Variable` for it that can read and write the
    value for the column's selected grid cell.

    `array` is a view of the memory block, which stores data for a 1D array that
    corresponds to a vertical column, but may internally be organized as a 1D or
    2D array.

    The value at level `k` beginning from the surface is accessed as:
    - 1D layout: `array[k]`
    - 2D layout with shape `(blocks, block_size)`:
      `array[k // block_size, k % block_size]`

    The view can have any stride, so it can select one variable from a memory
    block that holds several.

    It must hold `float`, `int`, or `bool` values, be writable, and have room for
    every level of a column.

    `memory` should be provided when the underlying memory block may change
    during a simulation. It can be omitted otherwise.
    """

    def __init__(
        self,
        array: np.ndarray,
        memory: LocalMemory | None = None,
    ) -> None:
        if not isinstance(array, np.ndarray):
            raise TypeError(
                f"A local variable must wrap a NumPy array, not {type(array).__name__}."
            )
        if array.ndim not in (1, 2) or array.size == 0:
            raise ValueError(
                f"A local variable needs an array with one or two dimensions and at "
                f"least one value, not shape {array.shape}."
            )
        if array.dtype.kind not in _KINDS or not array.dtype.isnative:
            raise TypeError(f"A local variable cannot hold values of type {array.dtype}")
        if not array.flags.writeable:
            raise ValueError("A local variable must wrap a writeable array.")
        if array.ndim == 1:
            array = array[:, np.newaxis]
        self._memory = LocalMemory(array) if memory is None else memory
        self._offset = _address(array) - self._memory.address
        self._shape: tuple[int, int] = (array.shape[0], array.shape[1])
        self._strides: tuple[int, int] = (array.strides[0], array.strides[1])
        self._dtype = array.dtype
        self._array = array
        self._array_address = self._memory.address

    @property
    def memory(self) -> LocalMemory:
        """The block of memory that contains the variable."""
        return self._memory

    @property
    def offset(self) -> int:
        """The distance from the start of the memory block to the variables first value."""
        return self._offset

    @property
    def block_size(self) -> int:
        """Size of the contiguous memory sections for a variable."""
        return self._shape[1]

    @property
    def nlevels(self) -> int:
        """The number of vertical levels the variable can hold."""
        return self._shape[0] * self._shape[1]

    @property
    def strides(self) -> tuple[int, int]:
        """The distances in bytes between blocks, and between values in a block."""
        return self._strides

    @property
    def dtype(self) -> np.dtype[Any]:
        """The variable's data type."""
        return self._dtype

    @property
    def array(self) -> np.ndarray:
        """The view of the variable in its current location, with shape `(blocks, block_size)`."""
        address = self._memory.address
        if address != self._array_address:
            self._array = np.asarray(
                _Description(address + self._offset, self._dtype, self._shape, self._strides)
            )
            self._array_address = address
        return self._array

    def layout(self) -> tuple[Any, ...]:
        """Everything about the variable that stays the same when its memory moves."""
        return (
            self._memory.slot_address,
            self._offset,
            self._shape,
            self._strides,
            self._dtype,
        )
