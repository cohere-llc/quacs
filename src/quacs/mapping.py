# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The mapping from the variables that parameterizations use to the variables that a
host application has.

A configuration gives a `mapping`: a `dict` with a variable definition as each key. The
value says how the host application provides that variable:

- a string: the host application holds the variable, in the same units, under that name;
- a `Mapped`: the value is calculated from variables of the host application.

A variable that is not in the mapping has the same name in the host application.

```
mapping = {
    variables.surface_temperature: "skintemp",
    variables.air_pressure: Mapped(air_pressure, [fields.pressure_base, fields.pressure_p]),
}
```
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from quacs.accessors import Adjacent
from quacs.mapped import INPUT_SIDES, Input, MappedVariable, Sources, VariableMap
from quacs.shapes import GridShape
from quacs.variables import HOST_SIZED, Definition, is_definition


@dataclass(frozen=True)
class Element:
    """One value of a variable that has an extra dimension. Create these with `element`."""

    variable: Definition | Adjacent
    index: int


def element(variable: Definition | Adjacent, index: int) -> Element:
    """In the inputs of a `Mapped`, names one value of a variable with an extra dimension.

    `index` starts at 0. For example, `element(fields.soil_moisture_by_layer, 0)` is the
    soil moisture of the first soil layer.
    """
    return Element(variable, index)


# What a `Mapped` can be calculated from
type MappedInput = Definition | Adjacent | Element | float | int | bool


class Mapped:
    """Says how the value of a variable is calculated from a host application's variables.

    `read` is called with the value of each of `inputs`, in order, and returns the value
    of the variable in the units that the parameterizations use. It is called whenever a
    function reads the variable, for the place the function is applied to.

    An input is one of:

    - a variable definition: a variable of the host application, or another variable
      of the mapping;
    - `upper()` or `lower()` of the definition of a variable with one value per
      interface, for a variable with one value per grid cell;
    - `element()` of the definition of a variable with an extra dimension;
    - a number.

    A variable with levels can only be calculated from variables at the same grid cell
    or interface, and from variables without levels. A variable without levels can only
    be calculated from variables without levels.

    `write` and `to` let functions set the variable. `write` is called with the value
    to set, followed by the values of `inputs`, and returns the value to store in `to`,
    which is the definition of the host application's variable that holds the property.
    Without them, the variable is read-only. When a parameterization owns the variable,
    the host application creates `to`.

    `read` and `write` must apply plain numeric code to plain numbers, like any function
    that a `for_each_*` function calls. QUACS compiles them.

    For example, a host application that holds a species as a mass mixing ratio, for
    parameterizations that use concentrations:
    ```
    def concentration(mixing_ratio, air_density, molar_mass):
        return mixing_ratio * air_density / molar_mass

    def mixing_ratio(concentration, mixing_ratio, air_density, molar_mass):
        return concentration * molar_mass / air_density

    Mapped(concentration, [fields.o3, fields.rho, 0.048], write=mixing_ratio, to=fields.o3)
    ```
    """

    def __init__(
        self,
        read: Callable[..., Any],
        inputs: Sequence[MappedInput] = (),
        *,
        write: Callable[..., Any] | None = None,
        to: Definition | None = None,
    ) -> None:
        if not callable(read):
            raise TypeError(f"`read` must be a function, not {read!r}.")
        if isinstance(inputs, str) or not isinstance(inputs, Sequence):
            raise TypeError(f"`inputs` must be a list, not {inputs!r}.")
        if (write is None) != (to is None):
            raise TypeError(
                "`write` and `to` are given together: the function that converts a value, "
                "and the variable of the host application that it is stored in."
            )
        if write is not None and not callable(write):
            raise TypeError(f"`write` must be a function, not {write!r}.")
        self.read = read
        self.inputs = tuple(inputs)
        self.write = write
        self.to = to


# The type of the keys is loose so that type checkers accept a dict of any definitions.
# `variable_map` checks that each key is a definition.
type VariableMapping = Mapping[type[Any], str | Mapped]


def variable_map(mapping: VariableMapping | None) -> VariableMap:
    """Returns how a host application provides each variable, for a `mapping`.

    Raises `TypeError` if a key is not a variable definition, a value is not a string
    or a `Mapped`, or an input of a `Mapped` is not something a value can be calculated
    from. Raises `ValueError` if a variable is mapped in two different ways, or a
    `Mapped` cannot be calculated: a variable it uses is at another kind of place, or
    variables are calculated from each other.
    """
    if mapping is None:
        return VariableMap()
    if not isinstance(mapping, Mapping):
        raise TypeError(f"`mapping` must be a dict, not {type(mapping).__name__}.")
    names: dict[str, str] = {}
    entries: dict[str, tuple[Definition, Mapped]] = {}
    for definition, value in mapping.items():
        if not is_definition(definition) or not isinstance(value, (str, Mapped)):
            raise TypeError(
                f"`mapping` must give the host application's name for a variable as a "
                f"string, or a `Mapped`, for a QUACS variable definition. It has "
                f"{definition!r}: {value!r}"
            )
        name = definition.name
        known = entries[name][1] if name in entries else names.get(name)
        if known is not None and known != value:
            raise ValueError(
                f"Variable '{name}' is mapped in two ways: {_described(known)} and "
                f"{_described(value)}."
            )
        if isinstance(value, str):
            names[name] = value
        else:
            entries[name] = (definition, value)
    builder = _Builder(names, entries)
    for definition, _ in entries.values():
        builder.build(definition, ())
    return VariableMap(names, builder.mapped, builder.sources)


def _described(value: str | Mapped) -> str:
    return f"to the name '{value}'" if isinstance(value, str) else "with a `Mapped`"


class _Builder:
    """Makes the mapped variables of a mapping, each from the ones it is calculated from."""

    def __init__(
        self, names: Mapping[str, str], entries: Mapping[str, tuple[Definition, Mapped]]
    ) -> None:
        self._names = names
        # A definition is the mapped variable only if it is the one in the mapping. The
        # host application can have a variable of the same name.
        self._entries = {definition: mapped for definition, mapped in entries.values()}
        self.mapped: dict[str, MappedVariable] = {}
        self.sources: dict[str, Sources] = {}

    def build(self, definition: Definition, path: tuple[str, ...]) -> MappedVariable:
        name = definition.name
        if name in self.mapped:
            return self.mapped[name]
        if name in path:
            cycle = " -> ".join((*path[path.index(name) :], name))
            raise ValueError(f"Mapped variables are calculated from each other: {cycle}.")
        mapped = self._entries[definition]
        if definition.hook_scoped:
            raise ValueError(
                f"The hook-scoped variable '{name}' is in `mapping`, but the host "
                f"application does not have hook-scoped variables."
            )
        if definition.extra_dimension is not None:
            raise ValueError(
                f"Variable '{name}' has an extra dimension, so it cannot be a `Mapped`."
            )
        inputs: list[Input | MappedVariable | float | int | bool] = []
        reads: dict[tuple[Definition, str], None] = {}
        for position, given in enumerate(mapped.inputs, start=1):
            if isinstance(given, (float, int, bool)):
                inputs.append(given)
                continue
            source, side, index = _source(name, position, given)
            _check_input(definition, position, source, side, index)
            if source in self._entries:
                if index is not None:
                    raise ValueError(
                        f"Input {position} of the mapping of '{name}' is an element of "
                        f"'{source.name}', which is a `Mapped` and has no extra dimension."
                    )
                nested = self.build(source, (*path, name))
                inputs.append(nested if side is None else nested.at(side))
                reads.update(dict.fromkeys(self.sources[source.name].reads))
            else:
                host_name = self._names.get(source.name, source.name)
                inputs.append(Input(host_name, side, index))
                reads[source, host_name] = None
        target = None
        if mapped.to is not None:
            _check_target(definition, mapped.to, mapped.to in self._entries)
            target = (mapped.to, self._names.get(mapped.to.name, mapped.to.name))
        self.sources[name] = Sources(tuple(reads), target)
        self.mapped[name] = MappedVariable(
            name,
            definition.shape,
            mapped.read,
            tuple(inputs),
            mapped.write,
            None if target is None else target[1],
        )
        return self.mapped[name]


def _source(name: str, position: int, given: Any) -> tuple[Definition, Any, int | None]:
    """The definition, side, and index of an input that is a variable."""
    index = None
    side = None
    if isinstance(given, Element):
        index, given = given.index, given.variable
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise TypeError(
                f"Input {position} of the mapping of '{name}' is an element with the "
                f"index {index!r}. Give a whole number, starting at 0."
            )
    if isinstance(given, Adjacent):
        if given.definition is None:
            raise TypeError(
                f"Input {position} of the mapping of '{name}' names '{given.name}' at "
                f"its {given.side} side. Give the variable's definition, not its name: "
                f"{given.side}(definition)."
            )
        side, given = given.side, given.definition
    if not is_definition(given):
        raise TypeError(
            f"Input {position} of the mapping of '{name}' must be a variable definition, "
            f"upper() or lower() of one, element() of one, or a number, not {given!r}."
        )
    return given, side, index


def _check_input(
    definition: Definition, position: int, source: Definition, side: Any, index: int | None
) -> None:
    """Checks that a mapped variable can be calculated from a variable."""
    problem = f"Input {position} of the mapping of '{definition.name}' is '{source.name}'"
    if source.hook_scoped:
        raise ValueError(
            f"{problem}, which is hook-scoped. A `Mapped` is calculated from variables of "
            f"the host application."
        )
    if (source.extra_dimension is None) != (index is None):
        if index is None:
            raise ValueError(
                f"{problem}, which has an extra dimension. Say which value to use: "
                f"element({source.name}, index)."
            )
        raise ValueError(f"{problem}, which has no extra dimension, so it has no elements.")
    if index is not None and source.extra_dimension not in (None, HOST_SIZED):
        assert source.extra_dimension is not None
        if index >= source.extra_dimension:
            raise ValueError(
                f"{problem}, which has {source.extra_dimension} values in its extra "
                f"dimension. Index {index} is outside of it."
            )
    shape, source_shape = definition.shape, source.shape
    if source_shape is GridShape.DOMAIN or not source_shape.is_level_resolved:
        if side is not None:
            raise ValueError(f"{problem}, which has no levels, so it takes no selector.")
        if shape is GridShape.DOMAIN and source_shape is not GridShape.DOMAIN:
            raise ValueError(
                f"{problem}, which does not have one value for the whole domain, as "
                f"'{definition.name}' does."
            )
        return
    allowed = INPUT_SIDES.get((shape, source_shape))
    if allowed is None:
        raise ValueError(
            f"{problem}. A {shape.name} variable cannot be calculated from a "
            f"{source_shape.name} variable."
        )
    if side not in allowed:
        expected = " or ".join(f"{s}()" for s in allowed if s) or "no selector"
        raise ValueError(
            f"{problem}. For a {shape.name} variable, a {source_shape.name} variable must "
            f"be given with {expected}."
        )


def _check_target(definition: Definition, target: Any, is_mapped: bool) -> None:
    """Checks that the value of a mapped variable can be stored in a variable."""
    name = definition.name
    if not is_definition(target):
        raise TypeError(
            f"`to` of the mapping of '{name}' must be a variable definition, not {target!r}."
        )
    problem = f"`to` of the mapping of '{name}' is '{target.name}'"
    if is_mapped:
        raise ValueError(
            f"{problem}, which is a `Mapped`. A value is stored in a variable of the host "
            f"application."
        )
    if target.hook_scoped or target.extra_dimension is not None:
        raise ValueError(
            f"{problem}, which is hook-scoped or has an extra dimension. A value is "
            f"stored in a variable of the host application with one value at each place."
        )
    if definition.shape is GridShape.DOMAIN:
        raise ValueError(
            f"Variable '{name}' has one value for the whole domain, which only the host "
            f"application can set. Its mapping cannot have `write` and `to`."
        )
    if target.shape is not definition.shape:
        raise ValueError(
            f"{problem}, which is a {target.shape.name} variable. It must be a "
            f"{definition.shape.name} variable, like '{name}'."
        )
