# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The state of an aerosol, for parameterizations that add to it or read from it.

The aerosol is described by the `aerosol` section of a musica mechanism: its
representations (sections or modes) and the phases that each one carries. `AerosolState`
defines a variable for each piece of that state, with the names that the MIAM aerosol
model gives them, so that the same variables can be given to a MIAM solve.

A parameterization does not use those variables. It asks for the particles of a phase
with `AerosolState.particles`, and passes what it gets to a `for_each_*` operation. Its
function receives a `Particles`, whose methods are the same for every representation.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from musica.mechanism_configuration import Mechanism, UniformSection

from quacs.grouped import VariableGroup
from quacs.variables import Definition, PerCell, define

# How far the shares of a range of radii among the sections can be from adding up to 1
_COVERAGE_TOLERANCE = 1.0e-9


class Particles(Protocol):
    """The particles of one phase of an aerosol, in the grid cell that a function is
    applied to or that a column has selected.

    This is what a function passed to a `for_each_*` operation receives for the
    particles from `AerosolState.particles`.
    """

    def add_particles(self, mass: float, min_radius: float, max_radius: float) -> None:
        """Adds new particles with radii from `min_radius` to `max_radius` [m].

        `mass` is the mass of the new particles per volume of air [kg m-3]. The new
        particles have the composition that the particles were requested with. Their
        mass is spread evenly over the logarithm of the radius.

        Raises `ValueError` if the aerosol does not represent particles of every radius
        in the range.
        """
        ...

    def density(self, min_radius: float, max_radius: float) -> float:
        """Returns the density [kg m-3] of the particles of this phase with radii from
        `min_radius` to `max_radius` [m].

        It is the mass of the phase divided by its volume, for the species that the
        phase has in the grid cell now. Where the grid cell has no such particles, it is
        the density of new particles with the composition that the particles were
        requested with.
        """
        ...


@dataclass(frozen=True)
class _Section:
    """A section of an aerosol: particles with radii in one range [m]."""

    name: str
    min_radius: float
    max_radius: float
    phases: tuple[str, ...]


@dataclass(frozen=True)
class _Species:
    """A species of a phase, with its molecular weight [kg mol-1] and density [kg m-3]."""

    name: str
    molecular_weight: float | None
    density: float | None


class AerosolState:
    """The variables that hold the state of the aerosol of a mechanism.

    `mechanism` is a musica mechanism with an `aerosol` section. Every representation
    must be a `UniformSection`. Modes are not supported yet.

    `variables` has the definition of a variable for each species, in each phase, of
    each section: its amount per volume of air [mol m-3]. They are named as the MIAM
    aerosol model names them, `<section>.<phase>.<species>`, and are transported.
    `MicmChemistry` owns them when it is given the aerosol state.

    A host application that holds the aerosol in another form gives a `Mapped` for each
    variable in its `mapping`.
    """

    def __init__(self, mechanism: Mechanism) -> None:
        if not isinstance(mechanism, Mechanism):
            raise TypeError(
                f"An aerosol state needs a mechanism that was built in Python, not {mechanism!r}."
            )
        aerosol = mechanism.aerosol
        if aerosol is None or len(aerosol.representations) == 0:
            raise ValueError(f"The mechanism '{mechanism.name}' has no aerosol representations.")
        if (mechanism.version.major, mechanism.version.minor) < (1, 2):
            raise ValueError(
                f"A mechanism with an aerosol needs version 1.2 or newer, but the version of "
                f"'{mechanism.name}' is {mechanism.version.to_string()}. Build it with "
                f"`version=Version(1, 2, 0)`."
            )
        self.mechanism = mechanism
        weights = {species.name: species.molecular_weight_kg_mol for species in mechanism.species}
        self._phases = {
            phase.name: [
                _Species(species.name, weights.get(species.name), species.density_kg_m3)
                for species in phase.species
            ]
            for phase in mechanism.phases
        }
        self._sections: list[_Section] = []
        self._definitions: dict[tuple[str, str, str], Definition] = {}
        for representation in aerosol.representations:
            self._add(representation)

    @property
    def variables(self) -> list[Definition]:
        """The definition of the variable for each piece of state."""
        return list(self._definitions.values())

    def particles(self, phase: Any, composition: Mapping[Any, float]) -> VariableGroup:
        """Returns the particles of a phase, to request and to pass to a `for_each_*`
        operation, where the function receives a `Particles`.

        `phase` is the phase, or its name. `composition` gives the mole fraction of each
        species in new particles, by the species or its name. The fractions must add up
        to 1.

        A parameterization requests the variables behind the particles with
        `particles.update()` if it adds particles, or `particles.read_only()`.

        Raises `ValueError` if no section carries the phase, the sections that carry it
        overlap, or a species of the phase has no molecular weight or density.
        """
        phase_name = _name(phase)
        sections = sorted(
            (section for section in self._sections if phase_name in section.phases),
            key=lambda section: section.min_radius,
        )
        if not sections:
            raise ValueError(f"No section of the aerosol carries the phase '{phase_name}'.")
        for lower, upper in itertools.pairwise(sections):
            if upper.min_radius < lower.max_radius * (1.0 - _COVERAGE_TOLERANCE):
                raise ValueError(
                    f"Sections '{lower.name}' and '{upper.name}' both carry the phase "
                    f"'{phase_name}' for some radii. New particles of those radii could "
                    f"go to either."
                )
        species = self._phases[phase_name]
        if incomplete := [s.name for s in species if not s.molecular_weight or not s.density]:
            raise ValueError(
                f"Every species of the phase '{phase_name}' needs a molecular weight and a "
                f"density. Set `molecular_weight_kg_mol` for the species and "
                f"`density_kg_m3` for it in the phase: {', '.join(incomplete)}."
            )
        fractions = _fractions(phase_name, [s.name for s in species], composition)
        members = [
            self._definitions[section.name, phase_name, s.name]
            for section in sections
            for s in species
        ]
        source = _source(sections, species, fractions)
        return VariableGroup(f"{phase_name} particles", members, _methods(source))

    def _add(self, representation: Any) -> None:
        """Adds a representation of the mechanism, and the variables for its state."""
        if not isinstance(representation, UniformSection):
            raise NotImplementedError(
                f"The aerosol representation '{representation.name}' is a "
                f"{type(representation).__name__}. Only `UniformSection` is supported so far."
            )
        section = _Section(
            representation.name,
            float(representation.min_radius),
            float(representation.max_radius),
            tuple(representation.phases),
        )
        if not 0.0 < section.min_radius < section.max_radius:
            raise ValueError(
                f"Section '{section.name}' needs radii with 0 < minimum < maximum, not "
                f"{section.min_radius} and {section.max_radius}."
            )
        if any(section.name == other.name for other in self._sections):
            raise ValueError(f"Two aerosol representations are called '{section.name}'.")
        self._sections.append(section)
        for phase in section.phases:
            if phase not in self._phases:
                raise ValueError(
                    f"Section '{section.name}' carries the phase '{phase}', which the "
                    f"mechanism does not have."
                )
            for species in self._phases[phase]:
                properties: dict[str, Any] = {}
                if species.molecular_weight:
                    properties["molecular_weight_kg_mol"] = species.molecular_weight
                self._definitions[section.name, phase, species.name] = define(
                    f"{section.name}.{phase}.{species.name}",
                    PerCell[float],
                    units="mol m-3",
                    description=(
                        f"Amount of {species.name} in the {phase} phase of the "
                        f"{section.name} particles per volume of air"
                    ),
                    transported=True,
                    **properties,
                )


def _name(item: Any) -> str:
    """The name of a phase or species that is given as an object or as its name."""
    return item if isinstance(item, str) else str(item.name)


def _fractions(phase: str, species: list[str], composition: Mapping[Any, float]) -> list[float]:
    """The mole fraction of each species of a phase in new particles."""
    given = {_name(item): float(fraction) for item, fraction in composition.items()}
    if unknown := sorted(name for name in given if name not in species):
        raise ValueError(
            f"The composition has species that the phase '{phase}' does not have: "
            f"{', '.join(unknown)}. It has {', '.join(species)}."
        )
    if any(fraction < 0.0 for fraction in given.values()) or not math.isclose(
        sum(given.values()), 1.0, rel_tol=0.0, abs_tol=1.0e-9
    ):
        raise ValueError(
            f"The composition gives the mole fraction of each species of new particles. "
            f"The fractions must add up to 1, and none can be negative: {given}."
        )
    return [given.get(name, 0.0) for name in species]


def _log_overlap(lower: float, upper: float, section_lower: float, section_upper: float) -> float:
    """The width, in the logarithm of the radius, of the part of a range of radii that is
    in a section."""
    low = max(lower, section_lower)
    high = min(upper, section_upper)
    return math.log(high / low) if high > low else 0.0


def _source(sections: list[_Section], species: list[_Species], fractions: list[float]) -> str:
    """The text of the methods of the particles of a phase.

    The members are the variables of the species of the phase, for each section in turn.
    The text has one line for each variable that a method reads or sets, so that it does
    not depend on how each variable is stored.
    """
    weights = [float(s.molecular_weight or 0.0) for s in species]
    volumes = [weight / float(s.density or 1.0) for weight, s in zip(weights, species)]
    # The mean molecular weight of new particles [kg mol-1], and their volume per mole
    mean_weight = sum(x * weight for x, weight in zip(fractions, weights))
    mean_volume = sum(x * volume for x, volume in zip(fractions, volumes))
    count = len(species)

    def member(section: int, index: int) -> str:
        return f"members[{section * count + index}]"

    def overlap(section: _Section) -> str:
        bounds = f"{section.min_radius!r}, {section.max_radius!r}"
        return f"_log_overlap(min_radius, max_radius, {bounds})"

    check = [
        "    if not (min_radius > 0.0 and max_radius > min_radius):",
        "        raise ValueError('The radii of particles must be 0 < minimum < maximum.')",
    ]
    add = [
        "def add_particles(members, mass, min_radius, max_radius):",
        *check,
        "    width = math.log(max_radius / min_radius)",
        *(f"    share_{i} = {overlap(s)} / width" for i, s in enumerate(sections)),
        f"    covered = {' + '.join(f'share_{i}' for i in range(len(sections)))}",
        f"    if abs(covered - 1.0) > {_COVERAGE_TOLERANCE!r}:",
        "        raise ValueError(",
        "            'New particles have radii that no section of the aerosol carries.'",
        "        )",
    ]
    density = [
        "def density(members, min_radius, max_radius):",
        *check,
        "    mass = 0.0",
        "    volume = 0.0",
    ]
    for i, section in enumerate(sections):
        add.append(f"    if share_{i} > 0.0:")
        for j, fraction in enumerate(fractions):
            if fraction > 0.0:
                # moles of the species per mass of new particles [mol kg-1]
                moles = fraction / mean_weight
                add.append(
                    f"        {member(i, j)}.set(np.float64({member(i, j)}.get()) "
                    f"+ mass * share_{i} * {moles!r})"
                )
        # The part of the section that is in the range of radii
        width = math.log(section.max_radius / section.min_radius)
        density.append(f"    part = {overlap(section)} / {width!r}")
        density.append("    if part > 0.0:")
        for j in range(count):
            density.append(f"        amount = part * np.float64({member(i, j)}.get())")
            density.append(f"        mass += amount * {weights[j]!r}")
            density.append(f"        volume += amount * {volumes[j]!r}")
    density += [
        "    if volume > 0.0:",
        "        return mass / volume",
        f"    return {mean_weight / mean_volume!r}",
    ]
    return "\n".join([*add, "", "", *density, ""])


@functools.cache
def _methods(source: str) -> dict[str, Callable[..., Any]]:
    """The methods of the particles of a phase, from their text.

    Particles with the same text share their methods, so they are compiled once.
    """
    namespace: dict[str, Any] = {"math": math, "np": np, "_log_overlap": _log_overlap}
    exec(source, namespace)  # noqa: S102
    return {name: namespace[name] for name in ("add_particles", "density")}
