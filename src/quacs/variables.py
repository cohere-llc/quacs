# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Variable definition and requests.

A set of parameterizations defines each of its variables once, as a class, typically in
a dedicated module. Each parameterization requests the variables it needs from that set,
with the permissions it needs. The combination of a definition and the requested
permissions is a `VariableSpec`.
"""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, ClassVar, Final, Literal, TypeIs, get_args, get_origin

from quacs.shapes import GridShape

DType = Literal["float", "int", "bool"]

# The QUACS data type for each type of value a class definition can be given.
_DTYPES: dict[Any, DType] = {float: "float", int: "int", bool: "bool"}

# For `extra_dimension`: the host application decides how many values the dimension has.
HOST_SIZED: Final = -1


def check_extra_dimension(
    name: str,
    shape: GridShape,
    extra_dimension: object,
    *,
    transported: bool,
    hook_scoped: bool,
    owned: bool = False,
) -> None:
    """Checks that a variable can have the extra dimension it was given.

    `owned` says whether the variable is requested with `own()`.
    """
    if extra_dimension is None:
        return
    if (
        isinstance(extra_dimension, bool)
        or not isinstance(extra_dimension, int)
        or (extra_dimension < 1 and extra_dimension != HOST_SIZED)
    ):
        raise TypeError(
            f"Variable '{name}' has `extra_dimension` {extra_dimension!r}. Give the number "
            f"of values, or `HOST_SIZED`."
        )
    if shape is GridShape.DOMAIN or transported:
        raise ValueError(
            f"Variable '{name}' cannot have an extra dimension. A variable with one value "
            f"for the whole domain cannot, and neither can a transported variable."
        )
    if extra_dimension == HOST_SIZED and (hook_scoped or owned):
        raise ValueError(
            f"The extra dimension of variable '{name}' is sized by the host application, "
            f"so the host application must already have the variable. It cannot be "
            f"hook-scoped or requested with `own()`. Give the number of values instead."
        )


class VariableDefinition[T = float]:
    """Base class for parameterization variables.

    For each variable, create a class derived from the class for its shape and data type:
    ```
    class ozone(PerCell[float]):
        '''Ozone mixing ratio'''

        units = "mol mol-1"
        transported = True
        molar_mass = 0.0479982  # kg mol-1
    ```

    The shapes are `PerCell`, `PerInterface`, `PerSurfaceCell`, `PerModelTopCell`,
    `PerColumn`, and `PerDomain`. Data types may be `float`, `int`, or `bool`. Host
    applications choose the precision for `float` and `int`.

    `name` is the name of the class, unless the class sets `name`.

    `units` must be set.

    `description` is the first paragraph of the class's doc string, unless the class
    sets `description`.

    `transported` asks the host application to move the variable horizontally with the
    modelled air movement. Not all models (e.g., box or column models) support this, so
    it is not a guarantee of transport. Only `float` variables may be transported.

    `hook_scoped` variables are local to QUACS parameterizations and scoped to the
    duration of one hook. A hook-scoped variable cannot have one value for the whole
    domain. The host application does not have access to hook-scoped variables.
    Hook-scoped variables cannot be transported.

    `clear_at_hook_start` says whether the values of a hook-scoped variable should be
    set to zero or `False` when a hook starts. It defaults to `True`. With it set to
    `False`, it will hold values left over from the last hook it was used in.

    `extra_dimension` gives a variable more than one value at each place of its shape,
    such as one per soil layer for each column. It is the number of values, or
    `HOST_SIZED` when the host application decides how many there are. A function reads
    and sets them with an index that starts at 0: `get(index)` and `set(value, index)`,
    and `size()` returns how many there are. A variable with one value for the whole
    domain cannot have an extra dimension, and neither can a transported variable. A
    `HOST_SIZED` variable must already exist in the host application, so it cannot be
    hook-scoped or requested with `own()`.

    Intrinsic physical properties and other information associated with a variable may
    be set for a variable class and used in parameterizations.

    In functions passed to `for_each_*` operations, a variable definition class is the
    type of the argument for its variable:

    ```
    def react(
        o3: variables.ozone,
        temperature: variables.temperature,
    ) -> None:
        ...
    """

    name: ClassVar[str]
    shape: ClassVar[GridShape]
    dtype: ClassVar[DType] = "float"
    units: ClassVar[str]
    description: ClassVar[str] = ""
    transported: ClassVar[bool] = False
    hook_scoped: ClassVar[bool] = False
    clear_at_hook_start: ClassVar[bool] = True
    extra_dimension: ClassVar[int | None] = None

    def __init_subclass__(cls, shape: GridShape | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if shape is not None:
            # One of the classes for a shape, which definitions derive from.
            cls.shape = shape
            return
        if not hasattr(cls, "shape"):
            raise TypeError(
                f"Variable '{cls.__name__}' has no shape. Derive it from PerCell, "
                f"PerInterface, PerSurfaceCell, PerModelTopCell, PerColumn or PerDomain."
            )
        cls.name = vars(cls).get("name", cls.__name__)
        for base in types.get_original_bases(cls):
            origin = get_origin(base)
            if isinstance(origin, type) and issubclass(origin, VariableDefinition):
                (value_type,) = get_args(base)
                if value_type not in _DTYPES:
                    raise TypeError(
                        f"Variable '{cls.name}' cannot hold values of type {value_type!r}. "
                        f"Use float, int or bool."
                    )
                cls.dtype = _DTYPES[value_type]
        if not isinstance(getattr(cls, "units", None), str):
            raise TypeError(f"Variable '{cls.name}' needs `units`, as a string.")
        if "description" not in vars(cls) and cls.__doc__ is not None:
            cls.description = " ".join(inspect.cleandoc(cls.__doc__).split("\n\n")[0].split())
        if cls.transported and (cls.shape is not GridShape.CELL or cls.dtype != "float"):
            raise ValueError(
                f"Variable '{cls.name}' cannot be transported. Only float variables with "
                f"one value per grid cell are eligible."
            )
        if cls.hook_scoped and (cls.shape is GridShape.DOMAIN or cls.transported):
            raise ValueError(
                f"Variable '{cls.name}' cannot be hook-scoped. A hook-scoped variable "
                f"cannot have one value for the whole domain and cannot be transported."
            )
        if not cls.clear_at_hook_start and not cls.hook_scoped:
            raise ValueError(
                f"Variable '{cls.name}' sets `clear_at_hook_start` but is not a hook-"
                f"scoped variable."
            )
        check_extra_dimension(
            cls.name,
            cls.shape,
            cls.extra_dimension,
            transported=cls.transported,
            hook_scoped=cls.hook_scoped,
        )

    def __init__(self) -> None:
        raise TypeError(
            f"Variable '{type(self).__name__}' is a definition, and is not made into an "
            f"object. Use the class itself."
        )

    @classmethod
    def read_only(cls) -> VariableSpec:
        """Requests the variable for a parameterization that only reads it."""
        return cls._request(Permissions.READ_ONLY)

    @classmethod
    def update(cls) -> VariableSpec:
        """Requests a variable for a parameterization that adjusts its existing value."""
        return cls._request(Permissions.UPDATE)

    @classmethod
    def own(cls) -> VariableSpec:
        """Requests the variable for a parameterization that is responsible for setting
        its value.

        The host application creates the variable, unless it is hook-scoped.
        """
        return cls._request(Permissions.OWN)

    @classmethod
    def _request(cls, permissions: Permissions) -> VariableSpec:
        return VariableSpec(
            cls.name,
            cls.shape,
            cls.dtype,
            cls.units,
            cls.description,
            permissions,
            transported=cls.transported and permissions is Permissions.OWN,
            hook_scoped=cls.hook_scoped,
            clear_at_hook_start=cls.clear_at_hook_start,
            extra_dimension=cls.extra_dimension,
            definition=cls,
        )


class _Accessor[T]:
    """What a function passed to a `for_each_*` operation can do with its argument for a
    variable. See `quacs.accessors.Variable`."""

    def get(self, index: int | None = None) -> T:
        """Returns the value of the variable, at `index` of its extra dimension if it
        has one."""
        raise NotImplementedError

    def set(self, value: T, index: int | None = None) -> None:
        """Sets the value of the variable, at `index` of its extra dimension if it has
        one."""
        raise NotImplementedError

    def size(self) -> int:
        """Returns the number of values in the variable's extra dimension."""
        raise NotImplementedError


class PerCell[T = float](VariableDefinition[T], _Accessor[T], shape=GridShape.CELL):
    """A variable with one value per grid cell."""


class PerInterface[T = float](VariableDefinition[T], _Accessor[T], shape=GridShape.INTERFACE):
    """A variable with one value per interface between grid cells, including the surface
    and the model top."""


class PerSurfaceCell[T = float](VariableDefinition[T], _Accessor[T], shape=GridShape.SURFACE_CELL):
    """A variable with one value per column, for the grid cell at the surface."""


class PerModelTopCell[T = float](
    VariableDefinition[T], _Accessor[T], shape=GridShape.MODEL_TOP_CELL
):
    """A variable with one value per column, for the grid cell at the model top."""


class PerColumn[T = float](VariableDefinition[T], _Accessor[T], shape=GridShape.COLUMN):
    """A variable with one value per column, for the column as a whole."""


class PerDomain[T = float](VariableDefinition[T], shape=GridShape.DOMAIN):
    """A variable with one value for the whole domain.

    A function receives its value as a plain number, so the type of its argument is
    `Annotated[float, variables.time_step]`, for example.
    """


# A variable definition: a class derived from one of the classes for a shape.
type Definition = type[VariableDefinition[Any]]

# The host application's names for variables, by their definitions. The type of the keys
# is loose so that type checkers accept a dict of any definitions. `host_name_map` checks
# that each key is a definition.
type NameMap = Mapping[type[Any], str]


def is_definition(value: object) -> TypeIs[Definition]:
    """Whether `value` is the definition of a variable."""
    return (
        isinstance(value, type) and issubclass(value, VariableDefinition) and hasattr(value, "name")
    )


def define(
    name: str,
    base: Definition,
    *,
    units: str,
    description: str = "",
    transported: bool = False,
    hook_scoped: bool = False,
    clear_at_hook_start: bool = True,
    **properties: Any,
) -> Definition:
    """Defines a variable without writing a class, for definitions made by a program.

    `base` is the class for the variable's shape, with the type of its values, such as
    `PerCell[float]`. `properties` are any other properties of the variable, including
    `extra_dimension`.

    ```
    species = {name: define(name, PerCell[float], units="mol mol-1") for name in names}
    ```

    A definition made this way cannot be the type of a function's argument. Pass it to
    the `for_each_*` operation instead.
    """
    body = {
        "units": units,
        "description": description,
        "transported": transported,
        "hook_scoped": hook_scoped,
        "clear_at_hook_start": clear_at_hook_start,
        **properties,
    }
    definition: Definition = types.new_class(name, (base,), exec_body=lambda ns: ns.update(body))
    return definition


class Permissions(Enum):
    """Variable permissions requested by a parameterization.

    `OWN` should be used when a parameterization expects to be responsible for setting the
    value of the variable.

    `UPDATE` should be used when a parameterization
    uses the existing value of a variable in calculating its new value (e.g., raising the
    temperature by 1 degree).

    When a parameterization requests to `OWN` a variable that already exists in the host
    application and error is thrown.

    When more than one paramterization requests to `OWN` the same variable, an error is
    thrown.

    When a parameterization requests `READ_ONLY` or `UPDATE` for a variable that does
    not exist in the host application and has not been created with `OWN` permissions by
    another parameterization an error is thrown.

    A hook-scoped variable is not held by the host application. The parameterization that
    owns it must set its value before any other parameterization that runs in the same
    hook uses it.
    """

    READ_ONLY = auto()
    OWN = auto()
    UPDATE = auto()


@dataclass(frozen=True)
class VariableSpec:
    """Describes one state variable.

    An instance of `VariableSpec` includes enough information for a host application to
    locate or add a state variable requested by a parameterization. It is usually made
    from a variable definition using `read_only()`, `update()`, or `own()`.

    `name`, `shape`, `dtype`, `units`, `description`, `transported`, `hook_scoped`,
    `clear_at_hook_start`, and `extra_dimension` are as for `VariableDefinition`.

    `definition` is the variable class definition that the request was made from, if
    there is one. Any other properties of the variable can be read from it.
    """

    name: str
    shape: GridShape
    dtype: DType
    units: str
    description: str
    permissions: Permissions
    requested_by: str | None = None
    transported: bool = False
    hook_scoped: bool = False
    clear_at_hook_start: bool = True
    extra_dimension: int | None = None
    definition: Definition | None = field(default=None, compare=False, repr=False)


def host_name_map(names: NameMap | None) -> dict[str, str]:
    """Returns a host application's names for variable, keyed with the names the
    parameterizations use.

    `names` gives a mapping from the variable names used by QUACS parameterizations
    to the host variable names, when they differ:

    ```
    names = {variables.temperature: "t_host"}
    ```

    Raises `TypeError` if a key is not a variable definition or a host name is not
    a string, and `ValueError` if a variable is given two different host names.
    """
    host_names: dict[str, str] = {}
    if names is None:
        return host_names
    if not isinstance(names, Mapping):
        raise TypeError(f"`names` must be a dict, not {type(names).__name__}.")
    for definition, host_name in names.items():
        if not is_definition(definition) or not isinstance(host_name, str):
            raise TypeError(
                f"`names` must give the host application's name for a variable "
                f"as a string, for a QUACS variable definition. It has "
                f"{definition!r}: {host_name!r}"
            )
        if host_names.setdefault(definition.name, host_name) != host_name:
            raise ValueError(
                f"Variable '{definition.name}' is mapped to two names in the host "
                f"application: '{host_names[definition.name]}' and '{host_name}'."
            )
    return host_names


def attach_variables[T](variables: list[VariableSpec]) -> Callable[[type[T]], type[T]]:
    """Attaches variables with specified permissions to a Parameterization.

    Example usage:
    ```
    @attach_variables([variables.foo.read_only(), variables.bar.own()])
    class MyParam:
        def run(self, state: QuacsState) -> None:
            # reads foo and sets bar
            ...
    """

    def decorator(cls: type[T]) -> type[T]:
        def register_variables(self: type[T]) -> list[VariableSpec]:
            return list(variables)

        setattr(cls, "register_variables", register_variables)  # noqa: B010

        return cls

    return decorator


def requested_variables(parameterization: object) -> list[VariableSpec]:
    """Returns the variables that a parameterization requests."""
    register_variables = getattr(parameterization, "register_variables", None)
    if register_variables is None:
        return []
    return list(register_variables())
