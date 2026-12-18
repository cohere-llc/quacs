# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The state of an aerosol, for parameterizations that add to it or read from it.

The aerosol is described by the `aerosol` section of a musica mechanism: its
representations (sections and modes) and the phases that each one carries. `AerosolState`
defines a variable for each piece of that state, with the names and units that the MIAM
aerosol model gives them, so that the same variables can be given to a MIAM solve.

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
from typing import Any, Literal, Protocol

import numpy as np
from musica.mechanism_configuration import (
    Mechanism,
    SingleMomentMode,
    TwoMomentMode,
    UniformSection,
)

from quacs.grouped import VariableGroup
from quacs.variables import Definition, PerCell, define

# How far the shares of a range of radii among the representations can be from adding
# up to 1
_COVERAGE_TOLERANCE = 1.0e-9


class Particles(Protocol):
    """The particles of one phase of an aerosol, in the grid cell that a function is
    applied to or that a column has selected.

    This is what a function passed to a `for_each_*` operation receives for the
    particles from `AerosolState.particles`. Amounts are in the units that the aerosol
    state has: moles of the species of the phase per volume of air [mol m-3].
    """

    def add_particles(self, amount: float, min_radius: float, max_radius: float) -> None:
        """Adds new particles with radii from `min_radius` to `max_radius` [m].

        `amount` is the amount of the phase in the new particles [mol m-3]: the total
        of its species, which have the composition that the particles were requested
        with. The volume of the new particles is spread evenly over the logarithm of
        the radius. Their number is added where the aerosol keeps it.

        Raises `ValueError` if the aerosol does not take new particles of every radius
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
class _Representation:
    """A section or mode of an aerosol.

    `min_radius` and `max_radius` are the radii of the new particles that it takes [m].
    For a section, they are the radii of all of its particles.

    `mean_radius` is the geometric mean radius of a single-moment mode [m], and
    `log_width` is the logarithm of the geometric standard deviation of a mode.
    """

    name: str
    kind: Literal["section", "single-moment mode", "two-moment mode"]
    phases: tuple[str, ...]
    min_radius: float
    max_radius: float
    mean_radius: float = 0.0
    log_width: float = 0.0


@dataclass(frozen=True)
class _Species:
    """A species of a phase, with its molecular weight [kg mol-1] and density [kg m-3]."""

    name: str
    molecular_weight: float | None
    density: float | None


class ParticleGroup(VariableGroup):
    """The particles of a phase of an aerosol, from `AerosolState.particles`.

    `molecular_weight` is the mean molecular weight of new particles [kg mol-1], with
    the composition that the particles were requested with. A parameterization that
    calculates a mass of new particles divides it by this for `add_particles`.
    """

    molecular_weight: float


class AerosolState:
    """The variables that hold the state of the aerosol of a mechanism.

    `mechanism` is a musica mechanism with an `aerosol` section. Its representations
    can be sections (`UniformSection`) and modes (`SingleMomentMode` and
    `TwoMomentMode`). Their radii and geometric standard deviations are those of the
    mechanism in every grid cell.

    `variables` has the definition of a variable for each piece of state that the MIAM
    aerosol model has, with its name for it. They are transported:

    - `<representation>.<phase>.<species>`: the amount of each species, in each phase,
      of each representation per volume of air [mol m-3];
    - `<mode>.NUMBER_CONCENTRATION`: the number of particles of each two-moment mode
      per volume of air [m-3].

    `MicmChemistry` owns them when it is given the aerosol state. A host application
    that holds the aerosol in another form gives a `Mapped` for each variable in its
    `mapping`.

    `mode_radii` gives the radii [m] of the new particles that a mode takes, by the mode
    or its name: `{coarse: (1.0e-6, math.inf)}`. A mode takes new particles of every
    radius unless it is given. It is needed where more than one mode carries a phase,
    or a mode and sections do, so that new particles of each radius go to one of them.
    A section takes new particles with its own radii.
    """

    def __init__(
        self,
        mechanism: Mechanism,
        mode_radii: Mapping[Any, tuple[float, float]] | None = None,
    ) -> None:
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
        radii = {_name(mode): bounds for mode, bounds in (mode_radii or {}).items()}
        self._representations: list[_Representation] = []
        self._definitions: dict[tuple[str, str, str], Definition] = {}
        self._numbers: dict[str, Definition] = {}
        for described in aerosol.representations:
            self._add(_representation(described, radii.pop(described.name, None)))
        if radii:
            raise ValueError(
                f"`mode_radii` has radii for {', '.join(sorted(radii))}, which are not modes "
                f"of the aerosol."
            )

    @property
    def variables(self) -> list[Definition]:
        """The definition of the variable for each piece of state."""
        return [*self._definitions.values(), *self._numbers.values()]

    def particles(self, phase: Any, composition: Mapping[Any, float]) -> ParticleGroup:
        """Returns the particles of a phase, to request and to pass to a `for_each_*`
        operation, where the function receives a `Particles`.

        `phase` is the phase, or its name. `composition` gives the mole fraction of each
        species in the particles that are added, by the species or its name. The fractions
        must add up to 1.

        The particles are used like a variable: in any `for_each_*` operation, with
        `above()` and `below()`, or as `Annotated[Particles, particles]` in the type of
        an argument. A parameterization requests the variables behind them with
        `particles.update()` if it changes them, or `particles.read_only()`.

        Raises `ValueError` if no representation carries the phase, two of them take new
        particles of the same radius, or a species of the phase has no molecular weight
        or density.
        """
        phase_name = _name(phase)
        carriers = sorted(
            (carrier for carrier in self._representations if phase_name in carrier.phases),
            key=lambda carrier: carrier.min_radius,
        )
        if not carriers:
            raise ValueError(f"No section or mode of the aerosol carries the phase '{phase_name}'.")
        for lower, upper in itertools.pairwise(carriers):
            if upper.min_radius < lower.max_radius * (1.0 - _COVERAGE_TOLERANCE):
                raise ValueError(
                    f"'{lower.name}' and '{upper.name}' both carry the phase '{phase_name}' "
                    f"and take new particles of the same radii, so new particles of those "
                    f"radii could go to either. Give the radii that each mode takes with "
                    f"`mode_radii`."
                )
        species = self._phases[phase_name]
        if incomplete := [s.name for s in species if not s.molecular_weight or not s.density]:
            raise ValueError(
                f"Every species of the phase '{phase_name}' needs a molecular weight and a "
                f"density. Set `molecular_weight_kg_mol` for the species and "
                f"`density_kg_m3` for it in the phase: {', '.join(incomplete)}."
            )
        fractions = _fractions(phase_name, [s.name for s in species], composition)
        members: list[Definition] = []
        for carrier in carriers:
            members += [self._definitions[carrier.name, phase_name, s.name] for s in species]
            if carrier.kind == "two-moment mode":
                members.append(self._numbers[carrier.name])
        source = _source(carriers, species, fractions)
        group = ParticleGroup(f"{phase_name} particles", members, _methods(source))
        group.molecular_weight = sum(
            fraction * float(s.molecular_weight or 0.0) for fraction, s in zip(fractions, species)
        )
        return group

    def _add(self, representation: _Representation) -> None:
        """Adds a representation of the mechanism, and the variables for its state."""
        name = representation.name
        if any(name == other.name for other in self._representations):
            raise ValueError(f"Two aerosol representations are called '{name}'.")
        self._representations.append(representation)
        for phase in representation.phases:
            if phase not in self._phases:
                raise ValueError(
                    f"The {representation.kind} '{name}' carries the phase '{phase}', which "
                    f"the mechanism does not have."
                )
            for species in self._phases[phase]:
                properties: dict[str, Any] = {}
                if species.molecular_weight:
                    properties["molecular_weight_kg_mol"] = species.molecular_weight
                self._definitions[name, phase, species.name] = define(
                    f"{name}.{phase}.{species.name}",
                    PerCell[float],
                    units="mol m-3",
                    description=(
                        f"Amount of {species.name} in the {phase} phase of the {name} "
                        f"particles per volume of air"
                    ),
                    transported=True,
                    **properties,
                )
        if representation.kind == "two-moment mode":
            self._numbers[name] = define(
                f"{name}.NUMBER_CONCENTRATION",
                PerCell[float],
                units="m-3",
                description=f"Number of {name} particles per volume of air",
                transported=True,
            )


def _name(item: Any) -> str:
    """The name of a phase, species or mode that is given as an object or as its name."""
    return item if isinstance(item, str) else str(item.name)


def _representation(described: Any, radii: tuple[float, float] | None) -> _Representation:
    """A representation of a mechanism, with the radii of the new particles it takes.

    `radii` are the radii that a mode was given.
    """
    name, phases = described.name, tuple(described.phases)
    if isinstance(described, UniformSection):
        if radii is not None:
            raise ValueError(
                f"`mode_radii` has radii for '{name}', which is a section. A section takes "
                f"new particles with its own radii."
            )
        section = _Representation(
            name, "section", phases, float(described.min_radius), float(described.max_radius)
        )
        if not 0.0 < section.min_radius < section.max_radius:
            raise ValueError(
                f"Section '{name}' needs radii with 0 < minimum < maximum, not "
                f"{section.min_radius} and {section.max_radius}."
            )
        return section
    if not isinstance(described, (SingleMomentMode, TwoMomentMode)):
        raise NotImplementedError(
            f"The aerosol representation '{name}' is a {type(described).__name__}, which is "
            f"not supported."
        )
    min_radius, max_radius = (0.0, math.inf) if radii is None else map(float, radii)
    if not 0.0 <= min_radius < max_radius:
        raise ValueError(
            f"The radii of the new particles that mode '{name}' takes must be "
            f"0 <= minimum < maximum, not {min_radius} and {max_radius}."
        )
    deviation = float(described.geometric_standard_deviation)
    if not deviation >= 1.0:
        raise ValueError(
            f"Mode '{name}' needs a geometric standard deviation of at least 1, not {deviation}."
        )
    if isinstance(described, TwoMomentMode):
        return _Representation(
            name, "two-moment mode", phases, min_radius, max_radius, log_width=math.log(deviation)
        )
    mean_radius = float(described.geometric_mean_radius)
    if not mean_radius > 0.0:
        raise ValueError(
            f"Mode '{name}' needs a geometric mean radius greater than 0, not {mean_radius}."
        )
    return _Representation(
        name, "single-moment mode", phases, min_radius, max_radius, mean_radius, math.log(deviation)
    )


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


def _number_per_volume(lower: float, upper: float) -> float:
    """The number of particles per volume of particles [m-3], for particles whose volume
    is spread evenly over the logarithm of the radius from `lower` to `upper` [m]."""
    return (lower**-3 - upper**-3) / (4.0 * math.pi * math.log(upper / lower))


def _lognormal_part(lower: float, upper: float, median: float, log_width: float) -> float:
    """The part of the volume of a mode that is in particles with radii from `lower` to
    `upper`.

    `median` is the radius that half of the volume is below, and `log_width` is the
    logarithm of the geometric standard deviation. With a deviation of 1, every
    particle has the median radius.
    """
    if log_width <= 0.0:
        return 1.0 if lower <= median <= upper else 0.0
    scale = log_width * math.sqrt(2.0)
    below_upper = math.erf(math.log(upper / median) / scale)
    below_lower = math.erf(math.log(lower / median) / scale)
    return 0.5 * (below_upper - below_lower)


def _literal(value: float) -> str:
    """The text of a number in the methods."""
    return "math.inf" if math.isinf(value) else repr(float(value))


def _source(
    carriers: list[_Representation], species: list[_Species], fractions: list[float]
) -> str:
    """The text of the methods of the particles of a phase.

    The members are the variables of each representation that carries the phase, in
    turn: the species of the phase, then the number of particles of a two-moment mode.
    The text has one line for each variable that a method reads or sets, so that it does
    not depend on how each variable is stored.
    """
    weights = [float(s.molecular_weight or 0.0) for s in species]
    volumes = [weight / float(s.density or 1.0) for weight, s in zip(weights, species)]
    # The mean molecular weight of new particles [kg mol-1], and their volume per mole
    mean_weight = sum(x * weight for x, weight in zip(fractions, weights))
    mean_volume = sum(x * volume for x, volume in zip(fractions, volumes))
    count = len(species)

    # The place of each variable among the members
    places: list[list[str]] = []
    numbers: list[str | None] = []
    place = 0
    for carrier in carriers:
        places.append([f"members[{place + j}]" for j in range(count)])
        place += count
        numbers.append(f"members[{place}]" if carrier.kind == "two-moment mode" else None)
        place += carrier.kind == "two-moment mode"

    def read(member: str) -> str:
        return f"np.float64({member}.get())"

    def added(member: str, amount: str) -> str:
        return f"{member}.set({read(member)} + {amount})"

    def of_phase(k: int, factors: list[float]) -> str:
        """The text of a total over the species of representation `k`."""
        return " + ".join(f"{factor!r} * held_{k}_{j}" for j, factor in enumerate(factors))

    check = [
        "    if not (min_radius > 0.0 and max_radius > min_radius):",
        "        raise ValueError('The radii of particles must be 0 < minimum < maximum.')",
    ]
    held = [
        f"    held_{k}_{j} = {read(places[k][j])}"
        for k in range(len(carriers))
        for j in range(count)
    ]

    add = ["def add_particles(members, amount, min_radius, max_radius):", *check]
    add.append("    width = math.log(max_radius / min_radius)")
    for k, carrier in enumerate(carriers):
        add += [
            f"    low_{k} = max(min_radius, {_literal(carrier.min_radius)})",
            f"    high_{k} = min(max_radius, {_literal(carrier.max_radius)})",
            f"    share_{k} = math.log(high_{k} / low_{k}) / width if high_{k} > low_{k} else 0.0",
        ]
    add += [
        f"    covered = {' + '.join(f'share_{k}' for k in range(len(carriers)))}",
        f"    if abs(covered - 1.0) > {_COVERAGE_TOLERANCE!r}:",
        "        raise ValueError(",
        "            'New particles have radii that no section or mode of the aerosol takes.'",
        "        )",
    ]
    for k in range(len(carriers)):
        add.append(f"    if share_{k} > 0.0:")
        add += [
            f"        {added(places[k][j], f'amount * share_{k} * {fraction!r}')}"
            for j, fraction in enumerate(fractions)
            if fraction > 0.0
        ]
        if (number := numbers[k]) is not None:
            new = f"amount * share_{k} * {mean_volume!r} * _number_per_volume(low_{k}, high_{k})"
            add.append(f"        {added(number, new)}")

    density = ["def density(members, min_radius, max_radius):", *check, *held]
    density += ["    mass = 0.0", "    volume = 0.0"]
    for k, carrier in enumerate(carriers):
        if carrier.kind == "section":
            # The part of the section that is in the range of radii
            width = math.log(carrier.max_radius / carrier.min_radius)
            bounds = f"{carrier.min_radius!r}, {carrier.max_radius!r}"
            density.append(f"    part = _log_overlap(min_radius, max_radius, {bounds}) / {width!r}")
        elif carrier.kind == "single-moment mode":
            # The radius that half of the volume of the mode is below
            median = carrier.mean_radius * math.exp(3.0 * carrier.log_width**2)
            density.append(
                f"    part = _lognormal_part(min_radius, max_radius, {median!r}, "
                f"{carrier.log_width!r})"
            )
        else:
            # The radius of a particle with the mean volume, and from it the radius that
            # half of the volume of the mode is below
            spread = math.exp(1.5 * carrier.log_width**2)
            mean_volume_radius = f"(3.0 * volume_{k} / (4.0 * math.pi * number_{k})) ** (1.0 / 3.0)"
            part = f"_lognormal_part(min_radius, max_radius, median, {carrier.log_width!r})"
            density += [
                "    part = 0.0",
                f"    volume_{k} = {of_phase(k, volumes)}",
                f"    number_{k} = {read(str(numbers[k]))}",
                f"    if volume_{k} > 0.0 and number_{k} > 0.0:",
                f"        median = {mean_volume_radius} * {spread!r}",
                f"        part = {part}",
            ]
        density += [
            "    if part > 0.0:",
            f"        mass += part * ({of_phase(k, weights)})",
            f"        volume += part * ({of_phase(k, volumes)})",
        ]
    density += [
        "    if volume > 0.0:",
        "        return mass / volume",
        f"    return {mean_weight / mean_volume!r}",
    ]
    return "\n".join([*add, "", "", *density, ""])


def _log_overlap(lower: float, upper: float, section_lower: float, section_upper: float) -> float:
    """The width, in the logarithm of the radius, of the part of a range of radii that is
    in a section."""
    low = max(lower, section_lower)
    high = min(upper, section_upper)
    return math.log(high / low) if high > low else 0.0


@functools.cache
def _methods(source: str) -> dict[str, Callable[..., Any]]:
    """The methods of the particles of a phase, from their text.

    Particles with the same text share their methods, so they are compiled once.
    """
    namespace: dict[str, Any] = {
        "math": math,
        "np": np,
        "_log_overlap": _log_overlap,
        "_lognormal_part": _lognormal_part,
        "_number_per_volume": _number_per_volume,
    }
    exec(source, namespace)  # noqa: S102
    return {name: namespace[name] for name in ("add_particles", "density")}
