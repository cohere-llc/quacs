# mypy: ignore-errors
# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Applies Numba-compiled parameterization functions over array-backed variables.

A function is compiled the first time it is run, together with the loop that applies
it to the model grid. Subsequent calls reuse the compiled code.

Inside compiled code, each accessor and the cursor are named tuples of plain integers:
memory addresses, strides, and offsets. Their methods are attached with Numba's extension
interface, and read and write the host application's memory directly.
"""

from __future__ import annotations

import functools
from collections import namedtuple
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numba
import numpy as np
from numba import types
from numba.core.errors import TypingError
from numba.extending import intrinsic, overload, overload_method

from quacs.exceptions import ReadOnlyVariableError
from quacs.grouped import READ_ONLY_REASON as GROUP_READ_ONLY_REASON
from quacs.jit import function_key, value_key
from quacs.local import LocalVariable
from quacs.mapped import READ_ONLY_REASON
from quacs.operations import (
    READ_ONLY_REASONS,
    Field,
    GroupField,
    MappedField,
    Operand,
    Operation,
    check_local,
)

# Marks the place of a local scalar among the compiled accessors of a call.
_SCALAR = object()

# The cursor's state is three 64-bit integers: the selected column, the selected level,
# and the position in the call of a read-only variable that a function tried to set, or
# -1 if there was no such error. There are their positions in the cursor tuple, and
# `_WORD` is their size in bytes.
_COLUMN = 0
_LEVEL = 1
_VIOLATION = 2
_WORD = 8


@functools.cache
def _loader(value_type: Any) -> Any:
    """A compiled function that reads one value of `value_type` from a memory address."""

    @intrinsic
    def load(typingctx, address):
        def codegen(context, builder, signature, args):
            pointer_type = context.get_data_type(value_type).as_pointer()
            pointer = builder.inttoptr(args[0], pointer_type)
            return context.unpack_value(builder, value_type, pointer)

        return value_type(types.intp), codegen

    return load


@functools.cache
def _storer(value_type: Any) -> Any:
    """A compiled function that writes one value of `value_type` to a memory address."""

    @intrinsic
    def store(typingctx, address, value):
        def codegen(context, builder, signature, args):
            pointer_type = context.get_data_type(value_type).as_pointer()
            pointer = builder.inttoptr(args[0], pointer_type)
            context.pack_value(builder, value_type, args[1], pointer)
            return context.get_dummy_value()

        return types.void(types.intp, value_type), codegen

    return store


_load_int = _loader(types.int64)
_store_int = _storer(types.int64)


# The cursor: the selected grid cell or interface of a column. Level 0 is at the surface.
# `state` is the address of the cursor's state
_Cursor = namedtuple("_Cursor", ["state", "nlevels"])


@overload_method(types.BaseNamedTuple, "step_toward_surface")
def _overload_step_toward_surface(cursor, count=1):
    if cursor.instance_class is not _Cursor:
        return None

    def step_toward_surface(cursor, count=1):
        level = _load_int(cursor.state + _WORD * _LEVEL) - count
        if level < 0 or level >= cursor.nlevels:
            raise IndexError("Cannot step beyond the surface or model top.")
        _store_int(cursor.state + _WORD * _LEVEL, level)

    return step_toward_surface


@overload_method(types.BaseNamedTuple, "step_toward_model_top")
def _overload_step_toward_model_top(cursor, count=1):
    if cursor.instance_class is not _Cursor:
        return None

    def step_toward_model_top(cursor, count=1):
        level = _load_int(cursor.state + _WORD * _LEVEL) + count
        if level < 0 or level >= cursor.nlevels:
            raise IndexError("Cannot step beyond the surface or model top.")
        _store_int(cursor.state + _WORD * _LEVEL, level)

    return step_toward_model_top


@overload_method(types.BaseNamedTuple, "select_surface_cell")
def _overload_select_surface_cell(cursor):
    if cursor.instance_class is not _Cursor:
        return None

    def select_surface_cell(cursor):
        _store_int(cursor.state + _WORD * _LEVEL, 0)

    return select_surface_cell


@overload_method(types.BaseNamedTuple, "select_model_top")
def _overload_select_model_top(cursor):
    if cursor.instance_class is not _Cursor:
        return None

    def select_model_top(cursor):
        _store_int(cursor.state + _WORD * _LEVEL, cursor.nlevels - 1)

    return select_model_top


@overload_method(types.BaseNamedTuple, "at_surface")
def _overload_at_surface(cursor, buffer=0):
    if cursor.instance_class is not _Cursor:
        return None

    def at_surface(cursor, buffer=0):
        return _load_int(cursor.state + _WORD * _LEVEL) <= buffer

    return at_surface


@overload_method(types.BaseNamedTuple, "at_model_top")
def _overload_at_model_top(cursor, buffer=0):
    if cursor.instance_class is not _Cursor:
        return None

    def at_model_top(cursor, buffer=0):
        return cursor.nlevels - 1 - _load_int(cursor.state + _WORD * _LEVEL) <= buffer

    return at_model_top


# Accessors. `address` is where the variable's first value is, the strides are in bytes,
# `extra_size` is the number of values in the variable's extra dimension (1 if it has
# none), `offset` is the variable's level relative to the cursor's, `state` is the
# address of the cursor's state, and `position` is the accessor's place in the call.
_ACCESSOR_FIELDS = (
    "address",
    "column_stride",
    "level_stride",
    "extra_stride",
    "extra_size",
    "offset",
    "state",
    "position",
)

# The kind of variable behind each accessor class: value type, per column, read-only,
# and whether it has an extra dimension.
_KINDS: dict[type, tuple[Any, bool, bool, bool]] = {}


@functools.cache
def _accessor_class(value_type: Any, per_column: bool, read_only: bool, indexed: bool) -> Any:
    """A named tuple class for accessors to one kind of variable.

    There is a class for each kind so that `get` and `set` are chosen when a function is
    compiled, and have no branches when it runs.
    """
    cls = namedtuple(f"_Accessor{len(_KINDS)}", _ACCESSOR_FIELDS)
    _KINDS[cls] = (value_type, per_column, read_only, indexed)
    return cls


# The kind behind each bound accessor class: value type, read-only, and whether the
# variable has an extra dimension.
_BOUND_KINDS: dict[type, tuple[Any, bool, bool]] = {}


@functools.cache
def _bound_class(value_type: Any, read_only: bool, indexed: bool) -> Any:
    """A named tuple class for accessors that hold the address of one value, or of the
    first value of an extra dimension.

    The loops over grid cells and interfaces make one of these for each variable at each
    grid cell or interface, so that `get` and `set` are a single read or write.
    """
    fields: tuple[str, ...] = ("pointer", "extra_stride", "extra_size") if indexed else ("pointer",)
    if read_only:
        fields += ("state", "position")
    cls = namedtuple(f"_BoundAccessor{len(_BOUND_KINDS)}", fields)
    _BOUND_KINDS[cls] = (value_type, read_only, indexed)
    return cls


# The kind of local variable behind each local accessor class: value type and block size
_LOCAL_KINDS: dict[type, tuple[Any, int]] = {}


@functools.cache
def _local_class(value_type: Any, block_size: int) -> Any:
    """A named tuple class for accessor to one kind of local variable.

    `slot` is where the address of the variables block of memory is kept.
    `offset` is the distance in bytes from there to the variable's first value,
    with strides in bytes.

    The address is read on every use, because the block can move.
    """
    fields = ("slot", "offset", "block_stride", "item_stride", "state")
    cls = namedtuple(f"_LocalAccessor{len(_LOCAL_KINDS)}", fields)
    _LOCAL_KINDS[cls] = (value_type, block_size)
    return cls


# The kind behind each mapped accessor class: the functions that calculate its value and
# convert a value to store, and for each input, the text that gives its value from its
# place among the accessor's inputs.
_MAPPED_KINDS: dict[type, tuple[Any, Any, tuple[str, ...]]] = {}

# The mapped accessor classes, by what identifies the kind
_MAPPED_CLASSES: dict[Any, type] = {}


def _getter(given: Any) -> str:
    """The text that gives the value of an input of a mapped variable."""
    if isinstance(given, Field):
        # A value is calculated in double precision, whatever precision the host stores.
        # In compiled code, `float()` leaves a single precision value as it is.
        return "np.float64({}.get())" if given.array.dtype.kind == "f" else "{}.get()"
    return "{}.get()" if isinstance(given, MappedField) else "{}"


def _mapped_class(field: MappedField) -> Any:
    """A named tuple class for accessors to one kind of mapped variable.

    `inputs` holds an accessor or a number for each input, and `target` is the accessor
    of the variable that a value is stored in, or `None`. Mapped variables that are
    calculated in the same way from the same kinds of variables share a class, so a
    function is compiled once for all of them.
    """
    getters = tuple(_getter(given) for given in field.inputs)
    key = (value_key(field.read), value_key(field.write), getters)
    cls = _MAPPED_CLASSES.get(key)
    if cls is None:
        fields = ("inputs", "target", "state", "position")
        cls = _MAPPED_CLASSES[key] = namedtuple(f"_MappedAccessor{len(_MAPPED_KINDS)}", fields)
        _MAPPED_KINDS[cls] = (field.read, field.write, getters)
    return cls


@functools.cache
def _mapped_methods(cls: type) -> tuple[Any, Any]:
    """The `get` and `set` of a mapped accessor class."""
    read, write, getters = _MAPPED_KINDS[cls]
    values = [getter.format(f"accessor.inputs[{i}]") for i, getter in enumerate(getters)]
    source = f"""
def get_mapped(accessor, index=None):
    return read({", ".join(values)})

def set_mapped(accessor, value, index=None):
    accessor.target.set(write({", ".join(["value", *values])}))
"""
    namespace: dict[str, Any] = {"read": read, "write": write, "np": np}
    exec(source, namespace)  # noqa: S102
    return namespace["get_mapped"], namespace["set_mapped"]


@functools.cache
def _mapped_bind(cls: type) -> Any:
    """The function that binds a mapped accessor to one grid cell or interface."""
    count = len(_MAPPED_KINDS[cls][2])
    inputs = "".join(f"_bind(argument.inputs[{i}], column, level), " for i in range(count))
    source = f"""
def bind_mapped(argument, column, level):
    return cls(
        ({inputs}),
        _bind(argument.target, column, level),
        argument.state,
        argument.position,
    )
"""
    namespace: dict[str, Any] = {"cls": cls, "_bind": _bind}
    exec(source, namespace)  # noqa: S102
    return namespace["bind_mapped"]


# The methods of each group accessor class, by the class and the name of the method
_GROUP_METHODS: dict[tuple[type, str], Any] = {}

# The number of members of each group accessor class
_GROUP_SIZES: dict[type, int] = {}

# The group accessor classes, by what identifies the kind
_GROUP_CLASSES: dict[Any, type] = {}

# The names of the methods of groups that Numba has been told about
_GROUP_METHOD_NAMES: set[str] = set()


def _register_group_method(name: str) -> None:
    """Tells Numba how to find the method called `name` of any group accessor.

    Numba uses one description for each name, so it serves the groups of every kind.
    """
    if name in _GROUP_METHOD_NAMES:
        return
    _GROUP_METHOD_NAMES.add(name)

    def overload_group_method(accessor, *arguments):
        method = _GROUP_METHODS.get((accessor.instance_class, name))
        if method is None:
            return None

        def call(accessor, *arguments):
            return method(accessor.members, *arguments)

        return call

    overload_method(types.BaseNamedTuple, name)(overload_group_method)


def _group_class(methods: Mapping[str, Callable[..., Any]], size: int) -> Any:
    """A named tuple class for accessors to one kind of group of variables.

    `members` holds an accessor for each member, or the value of a member with one value
    for the whole domain. Groups with the same methods and the same number of members
    share a class.
    """
    key = (tuple((name, value_key(method)) for name, method in methods.items()), size)
    cls = _GROUP_CLASSES.get(key)
    if cls is None:
        fields = ("members", "state", "position")
        cls = _GROUP_CLASSES[key] = namedtuple(f"_GroupAccessor{len(_GROUP_CLASSES)}", fields)
        _GROUP_SIZES[cls] = size
        for name, method in methods.items():
            _GROUP_METHODS[cls, name] = method
            _register_group_method(name)
    return cls


@functools.cache
def _group_bind(cls: type) -> Any:
    """The function that binds a group accessor to one grid cell or interface."""
    members = "".join(
        f"_bind(argument.members[{i}], column, level), " for i in range(_GROUP_SIZES[cls])
    )
    source = f"""
def bind_group(argument, column, level):
    return cls(({members}), argument.state, argument.position)
"""
    namespace: dict[str, Any] = {"cls": cls, "_bind": _bind}
    exec(source, namespace)  # noqa: S102
    return namespace["bind_group"]


@functools.cache
def _local_address(block_size: int) -> Any:
    """A compiled function that finds a local variable's value for the cursor's level.

    The value for level `k` is in block `k // block size`, at place `k % block_size`.
    The block size is a constant in the compiled code.
    """
    if block_size == 1:

        def address(accessor):
            level = _load_int(accessor.state + _WORD * _LEVEL)
            return _load_int(accessor.slot) + accessor.offset + level * accessor.block_stride

    elif block_size & (block_size - 1) == 0:
        shift = block_size.bit_length() - 1
        mask = block_size - 1

        def address(accessor):
            level = _load_int(accessor.state + _WORD * _LEVEL)
            return (
                _load_int(accessor.slot)
                + accessor.offset
                + (level >> shift) * accessor.block_stride
                + (level & mask) * accessor.item_stride
            )

    else:

        def address(accessor):
            level = _load_int(accessor.state + _WORD * _LEVEL)
            return (
                _load_int(accessor.slot)
                + accessor.offset
                + (level // block_size) * accessor.block_stride
                + (level % block_size) * accessor.item_stride
            )

    return numba.njit(inline="always")(address)


@numba.njit(inline="always")
def _column_address(accessor):
    """Where the value of a variable without levels is, for the cursor's column."""
    column = _load_int(accessor.state + _WORD * _COLUMN)
    return accessor.address + column * accessor.column_stride


@numba.njit(inline="always")
def _level_address(accessor):
    """Where the value of a variable with levels is, for the cursor's column and level."""
    column = _load_int(accessor.state + _WORD * _COLUMN)
    level = _load_int(accessor.state + _WORD * _LEVEL) + accessor.offset
    return accessor.address + column * accessor.column_stride + level * accessor.level_stride


@numba.njit(inline="always")
def _bound_address(accessor):
    """Where the value of a bound accessor is."""
    return accessor.pointer


@numba.njit
def _extra_offset(accessor, index):
    """The distance in bytes to a value along a variable's extra dimension."""
    if index < 0 or index >= accessor.extra_size:
        raise IndexError("An index is outside of a variable's extra dimension.")
    return index * accessor.extra_stride


def _kind(accessor: Any) -> tuple[Any, Any, bool, bool] | None:
    """The value type, address function, read-only flag, and extra-dimension flag of an
    accessor for a variable of the host application or a hook-scoped variable."""
    cls = getattr(accessor, "instance_class", None)
    bound = _BOUND_KINDS.get(cls)
    if bound is not None:
        return bound[0], _bound_address, bound[1], bound[2]
    kind = _KINDS.get(cls)
    if kind is None:
        return None
    value_type, per_column, read_only, indexed = kind
    return value_type, _column_address if per_column else _level_address, read_only, indexed


def _check_index(indexed: bool, index: Any) -> None:
    """Checks, when a function is compiled, that an index is given for a variable with an
    extra dimension, and only for one."""
    given = not (index is None or isinstance(index, (types.Omitted, types.NoneType)))
    if indexed and not given:
        raise TypingError(
            "A variable with an extra dimension needs an index: get(index) or set(value, index)."
        )
    if given and not indexed:
        raise TypingError("A variable without an extra dimension takes no index.")


@overload_method(types.BaseNamedTuple, "get")
def _overload_get(accessor, index=None):
    local = _LOCAL_KINDS.get(accessor.instance_class)
    if local is not None:
        _check_index(False, index)
        load_local = _loader(local[0])
        local_address = _local_address(local[1])

        def get_local(accessor, index=None):
            return load_local(local_address(accessor))

        return get_local

    if accessor.instance_class in _MAPPED_KINDS:
        _check_index(False, index)
        return _mapped_methods(accessor.instance_class)[0]

    kind = _kind(accessor)
    if kind is None:
        return None
    value_type, address, _, indexed = kind
    _check_index(indexed, index)
    load = _loader(value_type)

    def get_value(accessor, index=None):
        return load(address(accessor))

    def get_indexed(accessor, index=None):
        return load(address(accessor) + _extra_offset(accessor, index))

    return get_indexed if indexed else get_value


@overload_method(types.BaseNamedTuple, "set")
def _overload_set(accessor, value, index=None):
    local = _LOCAL_KINDS.get(accessor.instance_class)
    if local is not None:
        _check_index(False, index)
        store_local = _storer(local[0])
        local_address = _local_address(local[1])

        def set_local(accessor, value, index=None):
            store_local(local_address(accessor), value)

        return set_local

    def set_read_only(accessor, value, index=None):
        # Record any attempt to write to read-only memory
        _store_int(accessor.state + _WORD * _VIOLATION, accessor.position)

    mapped = _MAPPED_KINDS.get(accessor.instance_class)
    if mapped is not None:
        _check_index(False, index)
        # Without a function to convert a value back, the variable cannot be set.
        return set_read_only if mapped[1] is None else _mapped_methods(accessor.instance_class)[1]

    kind = _kind(accessor)
    if kind is None:
        return None
    value_type, address, read_only, indexed = kind
    _check_index(indexed, index)
    store = _storer(value_type)

    def set_value(accessor, value, index=None):
        store(address(accessor), value)

    def set_indexed(accessor, value, index=None):
        store(address(accessor) + _extra_offset(accessor, index), value)

    if read_only:
        return set_read_only
    return set_indexed if indexed else set_value


@overload_method(types.BaseNamedTuple, "size")
def _overload_size(accessor):
    kind = _kind(accessor)
    if kind is None:
        return None
    if not kind[3]:
        raise TypingError("A variable without an extra dimension has no size.")

    def size(accessor):
        return accessor.extra_size

    return size


def _accessor(field: Field, state: int, position: int) -> Any:
    per_column = field.level_offset is None
    indexed = field.array.ndim == 3
    cls = _accessor_class(numba.from_dtype(field.array.dtype), per_column, field.read_only, indexed)
    return cls(
        field.array.__array_interface__["data"][0],
        field.array.strides[0],
        0 if per_column else field.array.strides[1],
        field.array.strides[2] if indexed else 0,
        field.array.shape[2] if indexed else 1,
        field.level_offset or 0,
        state,
        position,
    )


def _mapped_accessor(field: MappedField, state: int, position: int) -> Any:
    inputs = tuple(
        _accessor(given, state, position)
        if isinstance(given, Field)
        else _mapped_accessor(given, state, position)
        if isinstance(given, MappedField)
        else given
        for given in field.inputs
    )
    target = None if field.target is None else _accessor(field.target, state, position)
    return _mapped_class(field)(inputs, target, state, position)


def _group_accessor(field: GroupField, state: int, position: int) -> Any:
    members = tuple(
        _accessor(member, state, position)
        if isinstance(member, Field)
        else _mapped_accessor(member, state, position)
        if isinstance(member, MappedField)
        else member
        for member in field.members
    )
    return _group_class(field.methods, len(field.members))(members, state, position)


def _local_accessor(local: LocalVariable, state: int) -> Any:
    cls = _local_class(numba.from_dtype(local.dtype), local.block_size)
    block_stride, item_stride = local.strides
    return cls(local.memory.slot_address, local.offset, block_stride, item_stride, state)


@numba.njit(inline="always")
def _column_pointer(argument, column, level):
    """Where the value of a variable without levels is, for a column."""
    return argument.address + column * argument.column_stride


@numba.njit(inline="always")
def _level_pointer(argument, column, level):
    """Where the value of a variable with levels is, for a column and level."""
    return (
        argument.address
        + column * argument.column_stride
        + (level + argument.offset) * argument.level_stride
    )


def _bind(argument, column, level):
    """Returns an accessor for one variable at one grid cell or interface.

    Anything that is not an accessor is returned unchanged.
    """
    raise NotImplementedError


@overload(_bind)
def _overload_bind(argument, column, level):
    cls = getattr(argument, "instance_class", None)
    if cls in _MAPPED_KINDS:
        return _mapped_bind(cls)
    if cls in _GROUP_SIZES:
        return _group_bind(cls)
    kind = _KINDS.get(cls)
    if kind is None:

        def unchanged(argument, column, level):
            return argument

        return unchanged

    value_type, per_column, read_only, indexed = kind
    bound = _bound_class(value_type, read_only, indexed)
    pointer = _column_pointer if per_column else _level_pointer

    def bind(argument, column, level):
        return bound(pointer(argument, column, level))

    def bind_read_only(argument, column, level):
        return bound(pointer(argument, column, level), argument.state, argument.position)

    def bind_indexed(argument, column, level):
        return bound(pointer(argument, column, level), argument.extra_stride, argument.extra_size)

    def bind_indexed_read_only(argument, column, level):
        return bound(
            pointer(argument, column, level),
            argument.extra_stride,
            argument.extra_size,
            argument.state,
            argument.position,
        )

    if indexed:
        return bind_indexed_read_only if read_only else bind_indexed
    return bind_read_only if read_only else bind


def _check_shape(operation: Operation, field: Field, ncolumns: int, nlevels: int) -> None:
    """Check that a function cannot reach outside a variable's memory."""
    if field.array.ndim == 2 or (field.array.ndim == 3 and field.array.shape[2] > 0):
        columns, levels = field.array.shape[:2]
        if field.level_offset is None:
            fits = levels == 1
        else:
            # The lowest and highest levels the operation selects where the variable
            # must exist. At the first and last interface, `_at` passes `None` instead.
            first = 1 if operation == "interface" else 0
            fits = first + field.level_offset >= 0 and nlevels - 1 + field.level_offset < levels
        if columns == ncolumns and fits:
            return
    raise ValueError(
        f"Variable '{field.name}' has shape {field.array.shape}, which does not fit a grid "
        f"of {ncolumns} columns and {nlevels} levels."
    )


def _check_mapped(operation: Operation, field: MappedField, ncolumns: int, nlevels: int) -> None:
    """Check that a function cannot reach outside the memory of the variables behind a
    mapped variable."""
    if field.level_offset is None or field.levels is None:
        first, last = 0, 0
    else:
        # The lowest and highest levels the operation selects where the mapped variable
        # has a value, which is where a function can read or set it.
        last = nlevels if operation == "interface" else nlevels - 1
        first = max(0, -field.level_offset)
        last = min(last, field.levels - 1 - field.level_offset)

    def check(given: Field | MappedField) -> None:
        if isinstance(given, MappedField):
            for nested in (*given.inputs, given.target):
                if isinstance(nested, (Field, MappedField)):
                    check(nested)
            return
        if given.array.ndim == 2 and given.array.shape[0] == ncolumns:
            levels = given.array.shape[1]
            if given.level_offset is None:
                fits = levels == 1
            else:
                fits = first + given.level_offset >= 0 and last + given.level_offset < levels
            if fits:
                return
        raise ValueError(
            f"Variable '{given.name}', which the mapped variable '{field.name}' uses, has "
            f"shape {given.array.shape}, which does not fit a grid of {ncolumns} columns "
            f"and {nlevels} levels."
        )

    check(field)


def _memory(array: np.ndarray) -> tuple[Any, ...]:
    """Where an array's data are in memory and how they are organized."""
    return (array.__array_interface__["data"][0], array.shape, array.strides, array.dtype)


def _layout(argument: Any) -> Any:
    """What kind of thing an argument of a call is, and where it is relative to the
    selected grid cell or interface."""
    if isinstance(argument, Field):
        return (argument.name, argument.level_offset, argument.read_only)
    if isinstance(argument, MappedField):
        return (
            _mapped_class(argument),
            argument.name,
            argument.level_offset,
            argument.read_only,
            tuple(_layout(given) for given in argument.inputs),
            _layout(argument.target),
        )
    if isinstance(argument, GroupField):
        members = tuple(_layout(member) for member in argument.members)
        return (_group_class(argument.methods, len(members)), argument.name, members)
    return "local" if isinstance(argument, LocalVariable) else None


def _where(argument: Any, nested: bool = False) -> Any:
    """Where the values of an argument of a call are in memory.

    A number among the inputs of a mapped variable, or the members of a group, is part
    of its accessor, so it is returned as it is. The accessor is made again when it
    changes.
    """
    if isinstance(argument, Field):
        return _memory(argument.array)
    if isinstance(argument, GroupField):
        return tuple(_where(member, nested=True) for member in argument.members)
    if isinstance(argument, MappedField):
        return (
            tuple(_where(given, nested=True) for given in argument.inputs),
            _where(argument.target),
        )
    # A local variable's entry doesn't change when it's block of memory moves
    if isinstance(argument, LocalVariable):
        return argument.layout()
    return argument if nested else None


def _at(entries: tuple[Any, ...], arguments: list[Operand], level: int) -> tuple[Any, ...]:
    """Variable entries for an interface.

    Adjacent grid cells that do not exist for this interface are set as `None`.
    """
    return tuple(
        None
        if (
            isinstance(argument, Field)
            and argument.level_offset is not None
            and not 0 <= level + argument.level_offset < argument.array.shape[1]
        )
        or (isinstance(argument, MappedField) and not argument.exists_at(level))
        else entry
        for entry, argument in zip(entries, arguments)
    )


def _with_scalars(entries: tuple[Any, ...], arguments: list[Operand]) -> tuple[Any, ...]:
    """Put the local scalar values for this call in order among the accessors."""
    return tuple(
        argument if entry is _SCALAR else entry for entry, argument in zip(entries, arguments)
    )


@numba.njit
def _run_columns(kernel, cursor, ncolumns, start_level, arguments):
    for column in range(ncolumns):
        _store_int(cursor.state + _WORD * _COLUMN, column)
        _store_int(cursor.state + _WORD * _LEVEL, start_level)
        kernel(cursor, *arguments)


@functools.cache
def _cell_loop(count: int) -> Any:
    """A compiled loop that applies a function with `count` arguments to every grid cell."""
    bound = ", ".join(f"_bind(arguments[{i}], column, level)" for i in range(count))
    source = f"""
def run_cells(kernel, ncolumns, nlevels, arguments):
    for column in range(ncolumns):
        for level in range(nlevels):
            kernel({bound})
"""
    namespace: dict[str, Any] = {"_bind": _bind}
    exec(source, namespace)  # noqa: S102
    return numba.njit(namespace["run_cells"])


@functools.cache
def _interface_loop(count: int) -> Any:
    """A compiled loop that applies a function with `count` arguments to every interface."""

    def bound(arguments: str, level: str) -> str:
        return ", ".join(f"_bind({arguments}[{i}], column, {level})" for i in range(count))

    source = f"""
def run_interfaces(kernel, ncolumns, nlevels, at_surface, between, at_top):
    for column in range(ncolumns):
        kernel({bound("at_surface", "0")})
        for interface in range(1, nlevels):
            kernel({bound("between", "interface")})
        kernel({bound("at_top", "nlevels")})
"""
    namespace: dict[str, Any] = {"_bind": _bind}
    exec(source, namespace)  # noqa: S102
    return numba.njit(namespace["run_interfaces"])


@dataclass(frozen=True, eq=False)
class _Plan:
    """The compiled objects for one function and the memory it is applied to.

    `state` is the cursor's state, which `cursor` and every accessor point to.
    `between`, `at_surface`, and `at_top` hold one entry per argument of the call. Only
    interface functions use `at_surface` and `at_top`.
    """

    kernel: Any
    state: np.ndarray
    cursor: Any
    between: tuple[Any, ...]
    at_surface: tuple[Any, ...]
    at_top: tuple[Any, ...]
    memory: tuple[Any, ...]


class CompiledEngine:
    """Compiles each function with Numba and applies it in a compiled loop."""

    def __init__(self, ncolumns: int, nlevels: int) -> None:
        self._ncolumns = ncolumns
        self._nlevels = nlevels
        self._kernels: dict[Any, Any] = {}
        self._plans: dict[Any, Any] = {}

    def run(
        self,
        operation: Operation,
        func: Callable[..., None],
        arguments: list[Operand],
        start_level: int = 0,
    ) -> None:
        plan = self._plan(operation, func, arguments)
        plan.state[_VIOLATION] = -1
        between = _with_scalars(plan.between, arguments)
        if operation == "cell":
            _cell_loop(len(arguments))(plan.kernel, self._ncolumns, self._nlevels, between)
        elif operation == "column":
            _run_columns(plan.kernel, plan.cursor, self._ncolumns, start_level, between)
        elif operation == "interface":
            _interface_loop(len(arguments))(
                plan.kernel,
                self._ncolumns,
                self._nlevels,
                _with_scalars(plan.at_surface, arguments),
                between,
                _with_scalars(plan.at_top, arguments),
            )
        else:
            msg = f"Operation '{operation}' not supported."
            raise NotImplementedError(msg)
        violation = int(plan.state[_VIOLATION])
        if violation >= 0:
            field = arguments[violation]
            assert isinstance(field, (Field, MappedField, GroupField))
            if isinstance(field, GroupField):
                raise ReadOnlyVariableError(field.name, GROUP_READ_ONLY_REASON)
            if isinstance(field, MappedField) and field.write is None:
                raise ReadOnlyVariableError(field.name, READ_ONLY_REASON)
            raise ReadOnlyVariableError(field.name, READ_ONLY_REASONS[operation])

    def _plan(
        self, operation: Operation, func: Callable[..., None], arguments: list[Operand]
    ) -> _Plan:
        kernel_key = function_key(func)
        layout = tuple(_layout(argument) for argument in arguments)
        memory = tuple(_where(argument) for argument in arguments)
        key = (operation, kernel_key, layout)
        plan = self._plans.get(key)
        # The accessors are rebuilt if the host application has moved a variable.
        if plan is None or plan.memory != memory:
            for argument in arguments:
                members = argument.members if isinstance(argument, GroupField) else (argument,)
                for member in members:
                    if isinstance(member, Field):
                        _check_shape(operation, member, self._ncolumns, self._nlevels)
                    elif isinstance(member, MappedField):
                        _check_mapped(operation, member, self._ncolumns, self._nlevels)
                    elif isinstance(member, LocalVariable):
                        check_local(member, self._nlevels)
            if kernel_key not in self._kernels:
                self._kernels[kernel_key] = numba.njit(func)
            state = np.zeros(3, dtype=np.int64)
            cursor = _Cursor(state.ctypes.data, self._nlevels)
            entries = tuple(
                _accessor(argument, cursor.state, position)
                if isinstance(argument, Field)
                else _mapped_accessor(argument, cursor.state, position)
                if isinstance(argument, MappedField)
                else _group_accessor(argument, cursor.state, position)
                if isinstance(argument, GroupField)
                else _local_accessor(argument, cursor.state)
                if isinstance(argument, LocalVariable)
                else _SCALAR
                for position, argument in enumerate(arguments)
            )
            plan = self._plans[key] = _Plan(
                kernel=self._kernels[kernel_key],
                state=state,
                cursor=cursor,
                between=entries,
                at_surface=_at(entries, arguments, 0),
                at_top=_at(entries, arguments, self._nlevels),
                memory=memory,
            )
        return plan
