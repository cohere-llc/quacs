# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Tests of the state of an aerosol, and the particles that parameterizations add to it."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

import musica
import musica.mechanism_configuration as mc
import numpy as np
import pytest

from quacs import Mapped, PerCell, PerDomain, QuacsState, Runtime, VariableSpec, define
from quacs.accessors import Column
from quacs.array_host import ArrayHostAdapter
from quacs.mapping import variable_map
from quacs.micm import AerosolState, MicmChemistry, Particles
from quacs.shapes import GridShape
from quacs.variables import Definition, Permissions

NCOLUMNS = 2
NLEVELS = 3

# The radii [m] that divide the sections
EDGES = (0.1e-6, 1.0e-6, 1.8e-6, 3.0e-6)

CARBONATE_WEIGHT, CARBONATE_DENSITY = 0.10009, 2710.0
SALT_WEIGHT, SALT_DENSITY = 0.05844, 2160.0
# The mole fraction of calcium carbonate in new particles. The rest is sodium chloride.
CARBONATE_FRACTION = 0.7
MEAN_WEIGHT = CARBONATE_FRACTION * CARBONATE_WEIGHT + (1.0 - CARBONATE_FRACTION) * SALT_WEIGHT

carbonate = mc.Species(name="calcium_carbonate", molecular_weight_kg_mol=CARBONATE_WEIGHT)
salt = mc.Species(name="sodium_chloride", molecular_weight_kg_mol=SALT_WEIGHT)
vapor = mc.Species(name="vapor")
gas = mc.Phase(name="gas", species=[vapor])
mineral = mc.Phase(
    name="mineral",
    species=[
        mc.PhaseSpecies(carbonate, density_kg_m3=CARBONATE_DENSITY),
        mc.PhaseSpecies(salt, density_kg_m3=SALT_DENSITY),
    ],
)
COMPOSITION = {carbonate: CARBONATE_FRACTION, salt: 1.0 - CARBONATE_FRACTION}


def sections(edges: tuple[float, ...] = EDGES, phase: Any = mineral) -> list[Any]:
    return [
        mc.UniformSection(name=f"bin_{i + 1}", phases=[phase], min_radius=lower, max_radius=upper)
        for i, (lower, upper) in enumerate(itertools.pairwise(edges))
    ]


def mechanism(representations: list[Any] | None = None, **settings: Any) -> Any:
    """A mechanism with a gas that decays, and mineral particles in three sections."""
    aerosol = mc.Aerosol(representations=sections() if representations is None else representations)
    return mc.Mechanism(
        **{
            "name": "dust",
            "version": mc.Version(1, 2, 0),
            "species": [vapor, carbonate, salt],
            "phases": [gas, mineral],
            "reactions": [mc.FirstOrderLoss(name="decay", reactants=[vapor], gas_phase=gas)],
            "aerosol": aerosol,
            **settings,
        }
    )


class Host(ArrayHostAdapter):
    """A host that creates each variable it is asked for, with a precision for the
    variables that are transported."""

    def __init__(self, compiled: bool, precision: type = np.float64) -> None:
        super().__init__(NCOLUMNS, NLEVELS, compiled=compiled)
        self.precision = precision
        self.arrays: dict[str, np.ndarray] = {}
        self.shapes: dict[str, GridShape] = {}

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self.shapes

    def view(self, host_name: str) -> np.ndarray:
        return self.arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        dtype = self.precision if spec.transported else np.float64
        self.arrays[spec.name] = np.zeros(self.view_shape(spec.shape), dtype)
        self.shapes[spec.name] = spec.shape

    def amounts(self, species: str) -> np.ndarray:
        """The amount of a species in each section: `[section, column, level]`."""
        return np.array(
            [self.arrays[f"bin_{i + 1}.mineral.{species}"] for i in range(len(EDGES) - 1)]
        )


def host_with(aerosol: AerosolState, compiled: bool) -> Host:
    host = Host(compiled)
    for definition in aerosol.variables:
        host.create_variable(definition.own())
    return host


def emit(
    column: Column, dust: Particles, mass: float, min_radius: float, max_radius: float
) -> None:
    """Adds particles to the grid cell at the surface."""
    dust.add_particles(mass, min_radius, max_radius)


def test_variables_are_named_as_miam_names_its_state() -> None:
    aerosol = AerosolState(mechanism())
    solver = musica.MICM(
        mechanism=aerosol.mechanism,
        solver_type=musica.SolverType.rosenbrock_standard_order,
        external_models=[musica.MIAM()],
    )
    in_miam = set(solver.create_state(1).get_species_ordering()) - {"vapor"}
    assert {definition.name for definition in aerosol.variables} == in_miam
    first = aerosol.variables[0]
    assert (first.name, first.units, first.transported, first.shape) == (
        "bin_1.mineral.calcium_carbonate",
        "mol m-3",
        True,
        GridShape.CELL,
    )
    assert first.molecular_weight_kg_mol == CARBONATE_WEIGHT  # type: ignore[attr-defined]


@pytest.mark.parametrize("compiled", [False, True])
def test_new_particles_go_to_the_sections_that_carry_their_radii(compiled: bool) -> None:
    aerosol = AerosolState(mechanism())
    dust = aerosol.particles(mineral, COMPOSITION)
    host = host_with(aerosol, compiled)
    state = QuacsState(host, {})

    # Particles with the radii of the second section
    state.for_each_column(emit, dust, 2.0e-9, EDGES[1], EDGES[2])
    expected = np.zeros((3, NCOLUMNS, NLEVELS))
    expected[1, :, 0] = 2.0e-9
    np.testing.assert_allclose(
        host.amounts("calcium_carbonate"), expected * CARBONATE_FRACTION / MEAN_WEIGHT, rtol=1e-15
    )
    np.testing.assert_allclose(
        host.amounts("sodium_chloride"),
        expected * (1.0 - CARBONATE_FRACTION) / MEAN_WEIGHT,
        rtol=1e-15,
    )

    # Particles with radii in parts of the first two sections are added to what is there.
    state.for_each_column(emit, dust, 3.0e-9, 0.5e-6, 1.5e-6)
    width = math.log(1.5 / 0.5)
    expected[0, :, 0] = 3.0e-9 * math.log(1.0 / 0.5) / width
    expected[1, :, 0] += 3.0e-9 * math.log(1.5 / 1.0) / width
    mass = (
        host.amounts("calcium_carbonate") * CARBONATE_WEIGHT
        + host.amounts("sodium_chloride") * SALT_WEIGHT
    )
    np.testing.assert_allclose(mass, expected, rtol=1e-14)
    np.testing.assert_allclose(mass.sum(axis=0)[:, 0], 5.0e-9, rtol=1e-14)


@pytest.mark.parametrize("compiled", [False, True])
def test_new_particles_that_no_section_carries_are_an_error(compiled: bool) -> None:
    aerosol = AerosolState(mechanism())
    host = host_with(aerosol, compiled)
    state = QuacsState(host, {})
    dust = aerosol.particles(mineral, COMPOSITION)
    with pytest.raises(ValueError, match="radii that no section of the aerosol carries"):
        state.for_each_column(emit, dust, 1.0e-9, 2.0e-6, 5.0e-6)
    with pytest.raises(ValueError, match="0 < minimum < maximum"):
        state.for_each_column(emit, dust, 1.0e-9, 2.0e-6, 2.0e-6)
    assert all(not array.any() for array in host.arrays.values())


@pytest.mark.parametrize("compiled", [False, True])
def test_density_is_diagnosed_from_the_particles_in_a_grid_cell(compiled: bool) -> None:
    def diagnose(dust: Particles, result: Any, min_radius: float, max_radius: float) -> None:
        result.set(dust.density(min_radius, max_radius))

    aerosol = AerosolState(mechanism())
    dust = aerosol.particles(mineral, COMPOSITION)
    host = host_with(aerosol, compiled)
    host.create_variable(define("result", PerCell[float], units="kg m-3").own())
    state = QuacsState(host, {})

    # Where there are no particles, the density is that of new particles.
    new_volume = (
        CARBONATE_FRACTION * CARBONATE_WEIGHT / CARBONATE_DENSITY
        + (1.0 - CARBONATE_FRACTION) * SALT_WEIGHT / SALT_DENSITY
    )
    state.for_each_cell(diagnose, dust, "result", EDGES[0], EDGES[3])
    np.testing.assert_allclose(host.arrays["result"], MEAN_WEIGHT / new_volume, rtol=1e-15)

    # Pure calcium carbonate in the first section and pure sodium chloride in the second
    host.arrays["bin_1.mineral.calcium_carbonate"][...] = 4.0e-8
    host.arrays["bin_2.mineral.sodium_chloride"][...] = 3.0e-8
    state.for_each_cell(diagnose, dust, "result", EDGES[0], EDGES[1])
    np.testing.assert_allclose(host.arrays["result"], CARBONATE_DENSITY, rtol=1e-15)
    state.for_each_cell(diagnose, dust, "result", EDGES[1], EDGES[3])
    np.testing.assert_allclose(host.arrays["result"], SALT_DENSITY, rtol=1e-15)

    # All of the first section, and the half of the second with the smaller radii
    middle = math.sqrt(EDGES[1] * EDGES[2])
    state.for_each_cell(diagnose, dust, "result", EDGES[0], middle)
    carbonate_mass, salt_mass = 4.0e-8 * CARBONATE_WEIGHT, 0.5 * 3.0e-8 * SALT_WEIGHT
    mixed = (carbonate_mass + salt_mass) / (
        carbonate_mass / CARBONATE_DENSITY + salt_mass / SALT_DENSITY
    )
    np.testing.assert_allclose(host.arrays["result"], mixed, rtol=1e-14)


class dry_air_density(PerCell[float]):
    units = "kg m-3"


def concentration(mixing_ratio: float, air_density: float, molar_mass: float) -> float:
    return mixing_ratio * air_density / molar_mass


def mixing_ratio(
    concentration: float, mixing_ratio: float, air_density: float, molar_mass: float
) -> float:
    return concentration * molar_mass / air_density


def tracers(aerosol: AerosolState, read_only: str) -> dict[Definition, Mapped]:
    """A mapping for a host application that holds the aerosol as mass mixing ratios.

    The variables of the section called `read_only` cannot be set.
    """
    mapping = {}
    for definition in aerosol.variables:
        tracer = define(definition.name, PerCell[float], units="kg kg-1", transported=True)
        weight = definition.molecular_weight_kg_mol  # type: ignore[attr-defined]
        inputs = [tracer, dry_air_density, weight]
        if definition.name.startswith(read_only):
            mapping[definition] = Mapped(concentration, inputs)
        else:
            mapping[definition] = Mapped(concentration, inputs, write=mixing_ratio, to=tracer)
    return mapping


@pytest.mark.parametrize("compiled", [False, True])
def test_particles_are_added_to_a_host_that_holds_mixing_ratios(compiled: bool) -> None:
    aerosol = AerosolState(mechanism())
    dust = aerosol.particles(mineral, COMPOSITION)
    host = Host(compiled, np.float32)
    for definition in aerosol.variables:
        host.create_variable(definition.own())
    host.create_variable(dry_air_density.own())
    host.arrays["dry_air_density"][...] = np.linspace(1.2, 0.4, NLEVELS)

    # A section that gets none of the particles is not written to, so it can be one
    # that cannot be set.
    state = QuacsState(host, variable_map(tracers(aerosol, read_only="bin_3")))
    state.for_each_column(emit, dust, 2.0e-9, EDGES[0], EDGES[1])

    expected = np.zeros((NCOLUMNS, NLEVELS))
    expected[:, 0] = 2.0e-9 * CARBONATE_FRACTION / MEAN_WEIGHT * CARBONATE_WEIGHT / 1.2
    np.testing.assert_allclose(host.arrays["bin_1.mineral.calcium_carbonate"], expected, rtol=1e-6)


class Dust:
    """Adds particles to the grid cell at the surface of every column."""

    name = "dust"

    def __init__(self, aerosol: AerosolState) -> None:
        self._dust = aerosol.particles(mineral, COMPOSITION)

    def register_variables(self) -> list[VariableSpec]:
        return self._dust.update()

    def run(self, state: QuacsState) -> None:
        state.for_each_column(emit, self._dust, 2.0e-9, EDGES[0], EDGES[1])


def variable(name: str, base: Definition = PerCell[float]) -> Definition:
    return define(name, base, units="")


def chemistry(mechanism: Any, **settings: Any) -> MicmChemistry:
    return MicmChemistry(
        mechanism,
        **{
            "species": {"vapor": variable("vapor").own()},
            "rate_parameters": {"LOSS.decay": 1.0e-3},
            "temperature": variable("temperature"),
            "pressure": variable("pressure"),
            "air_density": variable("air_density"),
            "time_step": variable("time_step", PerDomain[float]),
            **settings,
        },
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_chemistry_owns_the_state_that_parameterizations_add_to(compiled: bool) -> None:
    aerosol = AerosolState(mechanism())
    solve = chemistry(aerosol.mechanism, aerosol=aerosol)
    host = Host(compiled)
    for name, value in (("temperature", 280.0), ("pressure", 9.0e4), ("air_density", 38.7)):
        host.create_variable(variable(name).read_only())
        host.arrays[name][...] = value
    host.arrays["time_step"] = np.array(600.0)
    host.shapes["time_step"] = GridShape.DOMAIN
    try:
        runtime = Runtime(host, {"step": [Dust(aerosol), solve]})
        specs = runtime.register_variables()
        owned = {spec.name for spec in specs if spec.permissions is Permissions.OWN}
        assert owned == {"vapor", *(definition.name for definition in aerosol.variables)}
        host.allocate_registered_variables(specs)
        host.arrays["vapor"][...] = 1.0
        for _ in range(2):
            runtime.run_hook("step")
    finally:
        solve.close()
    # MICM solves the gas, and leaves the aerosol as the parameterization set it.
    np.testing.assert_allclose(host.arrays["vapor"], math.exp(-1.2), rtol=1e-3)
    added = host.amounts("calcium_carbonate")[0, :, 0] * CARBONATE_WEIGHT
    added += host.amounts("sodium_chloride")[0, :, 0] * SALT_WEIGHT
    np.testing.assert_allclose(added, 4.0e-9, rtol=1e-14)


def test_chemistry_needs_the_state_of_an_aerosol_it_can_use() -> None:
    with pytest.raises(ValueError, match=r"`aerosol=AerosolState\(mechanism\)`"):
        chemistry(mechanism())
    with pytest.raises(ValueError, match="state of the aerosol of the same mechanism"):
        chemistry(mechanism(), aerosol=AerosolState(mechanism()))
    process = mc.DissolvedReaction(phase=mineral)
    with_process = mechanism(aerosol=mc.Aerosol(representations=sections(), processes=[process]))
    with pytest.raises(ValueError, match="MIAM aerosol model, which is not supported yet"):
        chemistry(with_process, aerosol=AerosolState(with_process))


def test_aerosols_that_cannot_be_used_are_explained() -> None:
    with pytest.raises(ValueError, match="has no aerosol representations"):
        AerosolState(mechanism(aerosol=None))
    with pytest.raises(ValueError, match="needs version 1.2 or newer"):
        AerosolState(mechanism(version=mc.Version(1, 0, 0)))
    mode = mc.TwoMomentMode(name="coarse", phases=[mineral], geometric_standard_deviation=2.0)
    with pytest.raises(NotImplementedError, match="'coarse' is a TwoMomentMode"):
        AerosolState(mechanism([mode]))

    aerosol = AerosolState(mechanism())
    with pytest.raises(ValueError, match="No section of the aerosol carries the phase 'gas'"):
        aerosol.particles(gas, COMPOSITION)
    with pytest.raises(ValueError, match="must add up to 1"):
        aerosol.particles(mineral, {carbonate: 0.7, salt: 0.2})
    with pytest.raises(ValueError, match="'mineral' does not have: vapor"):
        aerosol.particles(mineral, {carbonate: 0.7, vapor: 0.3})
    overlapping = sections((0.1e-6, 1.0e-6)) + [
        mc.UniformSection(name="wide", phases=[mineral], min_radius=0.5e-6, max_radius=2.0e-6)
    ]
    with pytest.raises(ValueError, match="'bin_1' and 'wide' both carry the phase 'mineral'"):
        AerosolState(mechanism(overlapping)).particles(mineral, COMPOSITION)
    light = mc.Phase(name="light", species=[carbonate])
    no_density = mechanism(sections(phase=light), phases=[gas, light])
    with pytest.raises(ValueError, match="`density_kg_m3` for it in the phase: calcium_carbonate"):
        AerosolState(no_density).particles(light, {carbonate: 1.0})
