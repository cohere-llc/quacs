# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Provides access to MICM solvers and data structures, for combined solves of whole columns."""

from __future__ import annotations

import ctypes
import functools
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numba
import numpy as np
from numba import types

try:
    import musica
except ImportError as error:
    msg = "quacs.micm needs the musica package. Install it with `pip install quacs[micm]`."
    raise ImportError(msg) from error
from musica.mechanism_configuration import Mechanism

from quacs.compiled import _loader, _storer
from quacs.local import LocalMemory, LocalVariable

_MINIMUM_VERSION = (0, 19)


# MICM data structures


class _String(ctypes.Structure):
    _fields_ = (("value", ctypes.c_char_p), ("size", ctypes.c_size_t))


class _Error(ctypes.Structure):
    _fields_ = (
        ("code", ctypes.c_int),
        ("severity", ctypes.c_int),
        ("category", _String),
        ("message", _String),
    )


class _Mapping(ctypes.Structure):
    _fields_ = (("name", _String), ("index", ctypes.c_size_t))


class _Mappings(ctypes.Structure):
    _fields_ = (("mappings", ctypes.POINTER(_Mapping)), ("size", ctypes.c_size_t))


_HANDLE = ctypes.c_void_p
_ERROR = ctypes.POINTER(_Error)
_SIZE = ctypes.POINTER(ctypes.c_size_t)
_ORDERING = ctypes.POINTER(_Mappings)
_ADDRESS = ctypes.c_int64

# MICM C functions

# functions called by non-compiled Python
_SIGNATURES: dict[str, tuple[Any, list[Any]]] = {
    "CreateMicm": (_HANDLE, [ctypes.c_char_p, ctypes.c_int, _ERROR]),
    "CreateMicmFromConfigString": (_HANDLE, [ctypes.c_char_p, ctypes.c_int, _ERROR]),
    "DeleteMicm": (None, [_HANDLE, _ERROR]),
    "GetVectorSize": (ctypes.c_size_t, [ctypes.c_int]),
    "CreateMicmState": (_HANDLE, [_HANDLE, ctypes.c_size_t, _ERROR]),
    "DeleteState": (None, [_HANDLE, _ERROR]),
    "GetSpeciesOrdering": (None, [_HANDLE, _ORDERING, _ERROR]),
    "GetUserDefinedRateParametersOrdering": (None, [_HANDLE, _ORDERING, _ERROR]),
    "GetOrderedConcentrationsPointer": (_HANDLE, [_HANDLE, _SIZE, _ERROR]),
    "GetOrderedRateParametersPointer": (_HANDLE, [_HANDLE, _SIZE, _ERROR]),
    "GetConditionsPointer": (_HANDLE, [_HANDLE, _SIZE, _ERROR]),
    "DeleteMappings": (None, [_ORDERING]),
    "DeleteError": (None, [_ERROR]),
}

# functions called by compiled code (pointers treated as int64)
_COMPILED_SIGNATURES: dict[str, tuple[Any, list[Any]]] = {
    "MicmSolve": (None, [_ADDRESS, _ADDRESS, ctypes.c_double, _ADDRESS, _ADDRESS, _ADDRESS]),
    "DeleteString": (None, [_ADDRESS]),
    "GetOrderedConcentrationsPointer": (_ADDRESS, [_ADDRESS, _ADDRESS, _ADDRESS]),
}


# Helpers for njit compiler


@functools.cache
def _library() -> ctypes.CDLL:
    """The musica library, with the types of the functions that Python code calls."""
    version = tuple(int(part) for part in musica.__version__.split(".")[:2])
    if version < _MINIMUM_VERSION:
        msg = (
            f"quacs.micm needs musica {'.'.join(map(str, _MINIMUM_VERSION))} or newer, "
            f"but musica {musica.__version__} is installed."
        )
        raise RuntimeError(msg)
    folder = Path(musica.__file__).parent
    paths = sorted(folder.glob("libmusica.*"))
    if not paths:
        msg = f"The musica library was not found in '{folder}'."
        raise RuntimeError(msg)
    library = ctypes.CDLL(str(paths[0]))
    for name, (restype, argtypes) in _SIGNATURES.items():
        function = getattr(library, name)
        function.restype, function.argtypes = restype, argtypes
    return library


@functools.cache
def _compiled_function(name: str) -> Any:
    """A musica library function callable by compiled code."""
    function = _library()[name]
    function.restype, function.argtypes = _COMPILED_SIGNATURES[name]
    return function


# Wrappers and helpers for MICM C functions


def _call(function: Any, *arguments: Any) -> Any:
    """Calls a function of the musica library that returns an error as its last argument."""
    error = _Error()
    result = function(*arguments, ctypes.byref(error))
    try:
        if error.code != 0:
            msg = f"MICM reported an error: {(error.message.value or b'').decode()}"
            raise RuntimeError(msg)
    finally:
        _library().DeleteError(ctypes.byref(error))
    return result


def _create_micm(
    mechanism: Mechanism | str | Path,
    solver_type: int,
) -> int:
    """Creates a MICM solver for a provided mechanism.

    `mechanism` can be an in-code MICM mechanism or a path to a JSON/YAML file.
    `solver_type` must correspond to a valid enum value for a MICM solver type
    """
    library = _library()
    if isinstance(mechanism, (str, os.PathLike)):
        path = Path(mechanism)
        if not path.exists():
            msg = f"The MICM configuration '{path}' does not exist."
            raise FileNotFoundError(msg)
        micm: int = _call(library.CreateMicm, str(path).encode(), solver_type)
        return micm
    problems = mechanism.validate()
    if problems:
        lines = [
            f"  {problem['path'] or 'mechanism'}: {problem['message']}" for problem in problems
        ]
        if any((problem["path"] or "").endswith("gas_phase") for problem in problems):
            lines.append("Give every reaction its phase with `gas_phase=`.")
        msg = "A MICM solver cannot be built from the mechanism:\n" + "\n".join(lines)
        raise ValueError(msg)
    # the musica C API cannot accept a mechanism in Python, so it first is converted
    # to a text configuration file.
    text = json.dumps(mechanism.serialize())
    try:
        micm = _call(library.CreateMicmFromConfigString, text.encode(), solver_type)
    except RuntimeError as error:
        msg = f"{error}\nCheck that every species has a name, including third bodies."
        raise ValueError(msg) from error
    return micm


def _ordering(function: Any, state: int) -> tuple[str, ...]:
    """The names of MICM state variables or rate parameters, in the order they are stored.

    `function` can be `musica.GetSpeciesOrdering` or `musica.GetUserDefinedRateParametersOrdering`
    `state` is the address of MICM's state instance

    raises `RuntimeError` on gaps or repeats in the ordering
    """
    mappings = _Mappings()
    _call(function, state, ctypes.byref(mappings))
    try:
        indices = {
            mappings.mappings[i].name.value.decode(): int(mappings.mappings[i].index)
            for i in range(mappings.size)
        }
    finally:
        _library().DeleteMappings(ctypes.byref(mappings))
    names = tuple(sorted(indices, key=indices.__getitem__))
    if [indices[name] for name in names] != list(range(len(names))):
        msg = f"MICM gave an ordering with gaps or repeats: {indices}."
        raise RuntimeError(msg)
    return names


def _values(function: Any, state: int, shape: tuple[int, ...], size: int) -> np.ndarray:
    """View into a MICM data structure, as an array of the given shape.

    `size` is the expected size of the array

    raises `RuntimeError` if MICM's reported size does not match `size`.
    """
    reported = ctypes.c_size_t()
    address = _call(function, state, ctypes.byref(reported))
    if reported.value != size:
        msg = (
            f"MICM reports a size of {reported.value} where QUACS expects {size} for an "
            f"array of shape {shape}. This version of musica may not be supported."
        )
        raise RuntimeError(msg)
    count = math.prod(shape)
    if count == 0:
        return np.zeros(shape)
    memory = (ctypes.c_double * count).from_address(address)
    return np.ctypeslib.as_array(memory).reshape(shape)


def _njit[F: Callable[..., Any]](function: F) -> F:
    """Compiles a functions with Numba.

    The returned value is cast as a function called like `function`.
    """
    return cast("F", numba.njit(function))


_load_int = _loader(types.int64)
_store_int = _storer(types.int64)
_load_code = _loader(types.int32)
_load_byte = _loader(types.uint8)
_store_byte = _storer(types.uint8)

# offset in bytes for struct members, from the begining of the struct
_STRING_VALUE = _String.value.offset
_STRING_SIZE = _String.size.offset
_ERROR_MESSAGE = _Error.message.offset

# Location in the struct returned from a MICM solve, in bytes, for:
# - the number of solves
# - the number of failed solves
# - which solve failed first
# - the length of the failure message
_SOLVES = 0
_FAILURES = 8
_FIRST_FAILURE = 16
_MESSAGE_LENGTH = 24
_MESSAGE_SIZE = 128

# Message for a successful solve
_CONVERGED = tuple(b"Converged")


@_njit
def _converged(text: int, length: int) -> bool:
    """Checks for the success message in a MICM solver result string."""
    if length != len(_CONVERGED):
        return False
    for i in range(length):
        if _load_byte(text + i) != _CONVERGED[i]:
            return False
    return True


@_njit
def _record_failure(
    record: int,
    message: int,
    solve: int,
    text: int,
    length: int,
) -> None:
    failures = _load_int(record + _FAILURES)
    if failures == 0:
        length = min(length, _MESSAGE_SIZE)
        for i in range(length):
            _store_byte(message + i, _load_byte(text + i))
        _store_int(record + _FIRST_FAILURE, solve)
        _store_int(record + _MESSAGE_LENGTH, length)
    _store_int(record + _FAILURES, failures + 1)


def _compile_solve(
    micm: int,
    state: int,
    slot: int,
    record: int,
    message: int,
    error: int,
    outcome: int,
    statistics: int,
    size: int,
) -> Callable[[float], bool]:
    """The function that solves a column. Every argument is an address.

    It returns whether the solve converged.
    """
    micm_solve = _compiled_function("MicmSolve")
    delete_string = _compiled_function("DeleteString")
    concentrations = _compiled_function("GetOrderedConcentrationsPointer")

    @_njit
    def solve(time_step: float) -> bool:
        micm_solve(micm, state, time_step, outcome, statistics, error)
        solve_number = _load_int(record + _SOLVES)
        _store_int(record + _SOLVES, solve_number + 1)
        if _load_code(error) != 0:
            text = _load_int(error + _ERROR_MESSAGE + _STRING_VALUE)
            length = _load_int(error + _ERROR_MESSAGE + _STRING_SIZE)
            converged = False
        else:
            text = _load_int(outcome + _STRING_VALUE)
            length = _load_int(outcome + _STRING_SIZE)
            converged = _converged(text, length)
        if not converged:
            _record_failure(record, message, solve_number, text, length)
        # MICM makes a new text for every solve, and does not free the last one.
        delete_string(outcome)
        # MICM can move the concentrations during a solve.
        _store_int(slot, concentrations(state, size, error))
        return converged

    return solve


@dataclass(frozen=True)
class SolveReport:
    """Results from the solves of a column since its last report.

    `solves` are the total number of solve attempts
    `failures` are the number of failed solve attempts
    `first_failure` is the solve that failed first, starting at 0 or `None`
    `message` is MICM's description of the first failed solve, if there was one
    """

    solves: int
    failures: int
    first_failure: int | None
    message: str


class MicmSolver:
    """A MICM solver for a chemical mechanism

    `mechanism` is a musica `Mechanism` defined in Python, or the path of a MICM
    configuration file. A mechanism defined in Python must name every species, and give
    every reaction its phase with `gas_phase=`.

    `solver_type` must be a valid `musica.SolverType`

    `species` and `rate_parameters` are the names of the mechanism's species and
    user-defined rate parameters. `block_size` is the number of contiguous-in-memory
    grid cells for any gridded data.

    Call `close()` to free the solver.
    """

    def __init__(
        self,
        mechanism: Mechanism | str | Path,
        solver_type: Any = musica.SolverType.rosenbrock,
    ) -> None:
        if solver_type == musica.SolverType.cuda_rosenbrock:
            msg = "quacs.micm does not yet support CUDA solvers."
            raise ValueError(msg)
        library = _library()
        self._micm: int | None = _create_micm(mechanism, int(solver_type))
        self.block_size = int(library.GetVectorSize(int(solver_type)))
        state = _call(library.CreateMicmState, self._micm, 1)
        try:
            self.species = _ordering(library.GetSpeciesOrdering, state)
            self.rate_parameters = _ordering(library.GetUserDefinedRateParametersOrdering, state)
        finally:
            _call(library.DeleteState, state)

    def column(self, nlevels: int) -> MicmColumn:
        """Creates a MICM state for solving columns of `nlevels` grid cells."""
        if self._micm is None:
            msg = "The solver has been freed."
            raise RuntimeError(msg)
        return MicmColumn(self, self._micm, nlevels)

    def close(self) -> None:
        if self._micm is not None:
            _call(_library().DeleteMicm, self._micm)
            self._micm = None


class MicmColumn:
    """A MICM state for one column.

    Create with `MicmSolver.column()`.

    A function passed to `for_each_column()` can use a `MicmColumn` to solve chemistry by:
    - filling the local variables with current state data
    - calling `solve()`
    - and reading back the updated species concentrations

    `species`: the concentration of each species [mol m-3], by name
    `rate_parameters`: user-defined rate parameters by name
    environmental data: `temperature` [K], `pressure` [Pa], and `air_density` [mol m-3]
    `solve(time_step)`: advances the chemical system by `time_step` seconds, and returns
                        whether the solve converged

    Use `report()` to determine if any solver failures occurred.

    Use `close()` to free the state memory.
    """

    def __init__(self, solver: MicmSolver, micm: int, nlevels: int) -> None:
        library = _library()
        self._state: int | None = _call(library.CreateMicmState, micm, nlevels)
        state = self._state
        nblocks = -(-nlevels // solver.block_size)

        def blocks(function: Any, count: int) -> np.ndarray:
            """Memory in which level `k` of variable `i` is at `[k // L, i, k % L]`."""
            shape = (nblocks, count, solver.block_size)
            return _values(function, state, shape, math.prod(shape))

        concentrations = blocks(library.GetOrderedConcentrationsPointer, len(solver.species))
        parameters = blocks(library.GetOrderedRateParametersPointer, len(solver.rate_parameters))
        conditions = _values(library.GetConditionsPointer, state, (nlevels, 3), nlevels)

        # The memory location of the species concentrations may move during a solve
        self._concentrations = LocalMemory(concentrations)
        self.species = {
            name: LocalVariable(concentrations[:, i, :], self._concentrations)
            for i, name in enumerate(solver.species)
        }
        self.rate_parameters = {
            name: LocalVariable(parameters[:, i, :])
            for i, name in enumerate(solver.rate_parameters)
        }
        self.temperature = LocalVariable(conditions[:, 0])
        self.pressure = LocalVariable(conditions[:, 1])
        self.air_density = LocalVariable(conditions[:, 2])

        # Memory that the compiled solve uses
        self._record = np.zeros(4, dtype=np.int64)
        self._message = np.zeros(_MESSAGE_SIZE, dtype=np.uint8)
        self._error = _Error()
        self._outcome = _String()
        self._statistics = (ctypes.c_int64 * 32)()
        self._size = ctypes.c_size_t()
        self.solve = _compile_solve(
            micm,
            state,
            self._concentrations.slot_address,
            self._record.ctypes.data,
            self._message.ctypes.data,
            ctypes.addressof(self._error),
            ctypes.addressof(self._outcome),
            ctypes.addressof(self._statistics),
            ctypes.addressof(self._size),
        )

    def report(self) -> SolveReport:
        """Reports results from attempted solves since the last report, and resets the report."""
        solves, failures, first_failure, length = (int(value) for value in self._record)
        message = bytes(self._message[:length]).decode(errors="replace")
        self._record[:] = 0
        return SolveReport(solves, failures, first_failure if failures else None, message)

    def close(self) -> None:
        """Frees resources associated with the column."""
        if self._state is not None:
            library = _library()
            library.DeleteError(ctypes.byref(self._error))
            _call(library.DeleteState, self._state)
            self._state = None
