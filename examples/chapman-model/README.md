# Chapman Model Example

A small pure-Python "host model" that runs gas-phase chemistry through QUACS, solved by
[MICM](https://github.com/NCAR/micm). The chemistry is the Chapman mechanism, which
forms ozone from oxygen in sunlight:

```
O2 + light -> O + O
O + O2 + M -> O3 + M
O3 + light -> O + O2
O + O3     -> O2 + O2
```

This example needs the [musica](https://github.com/NCAR/musica) package, which contains
MICM and is an optional dependency of QUACS. See the
[toy model](../toy-model/README.md) for an introduction to QUACS that needs nothing
extra.

## Files

- `main.py`: the Chapman model. It sets up the host adapter and the parameterizations,
  sets the initial conditions, then runs five timesteps.
- `host_adapter.py`: `ChapmanHostAdapter`, the model's host adapter. The model has a
  grid of 4 columns by 3 levels and three variables of its own: `temperature`,
  `cos_solar_zenith_angle`, and `time_step`.
- `variables.py`: defines the variables used by the parameterizations.
- `parameterizations.py`: three parameterizations that set what the model does not have.
  - `Air` sets the `pressure` and `air_density` of every grid cell.
  - `Photolysis` sets `oxygen_photolysis_rate` and `ozone_photolysis_rate`, in
    proportion to the sunlight on each column.
  - `InitialComposition` sets the `oxygen` and `ozone` concentrations that the chemistry
    starts from.
- `config.py`: the QUACS configuration. It sets up `quacs.micm.MicmChemistry` to solve
  the chemical mechanism, says when each parameterization runs, and says how the model
  holds the species.

## Hooks

The Chapman model hands control to QUACS once before the first timestep, and once in
each timestep:

| Hook label           | Parameterizations, in order |
|----------------------|-----------------------------|
| `initial_conditions` | `air`, `initial_composition` |
| `chemistry`          | `air`, `photolysis`, `chapman` |

## Hook-scoped variables

The photolysis rate constants are set by `photolysis` and used by the chemistry in the
same hook. Nothing needs them afterwards, so `variables.py` defines them as hook-scoped:

```python
class ozone_photolysis_rate(PerCell[float]):
    """Rate constant of photolysis of ozone"""

    name = "PHOTO.O3"
    units = "s-1"
    is_rate_constant = True
    hook_scoped = True
```

QUACS keeps the values of a hook-scoped variable itself. The host application is not
asked to create it, and never sees it. Parameterizations request and use it like any
other variable: its owner sets it, and the parameterizations that run after its owner
in the same hook can read or update it. Every value is zero or `False` when a hook
starts, so nothing is carried from one hook to the next.

A definition can set `clear_at_hook_start = False` to skip the reseting of values
when the owning parameterization overwrites every value of the variable.

QUACS checks the hooks before the run starts. A hook that uses a hook-scoped variable
must run its owner first.

## How the chemistry is configured

The mechanism is defined in `config.py` with the Python API of musica:

```python
O3 = mc.Species(name="O3")
gas = mc.Phase(name="gas", species=[O, O2, O3, M])
mechanism = mc.Mechanism(name="Chapman", species=[O, O2, O3, M], phases=[gas], reactions=[...])
```

A mechanism for QUACS must name every species, including third bodies such as `M`, and
give every reaction its phase with `gas_phase=`. A MICM configuration file can be used
in place of the Python definition, by giving its path.

`MicmChemistry` is the parameterization that solves the mechanism. It is given:

```python
chemistry = MicmChemistry(
    mechanism,
    species={"O3": variables.ozone.own(), ...},
    rate_parameters={"PHOTO.O3": variables.ozone_photolysis_rate, ...},
    temperature=variables.temperature,
    pressure=variables.pressure,
    air_density=variables.air_density,
    time_step=variables.time_step,
)
```

- `species`: the variable for each species of the mechanism. A species requested with
  `own()` is created by the host application, one requested with `update()` must exist
  already, and one requested with `read_only()` is used but not changed.
- `rate_parameters`: a variable or a constant for each rate that the mechanism leaves to
  the host application, such as photolysis rates.
- `temperature` [K], `pressure` [Pa], `air_density` [mol m-3] and `time_step` [s].

The variable of each species is its concentration [mol m-3], which is what MICM works
with.

## Mapped variables

The Chapman model holds its species as molar mixing ratios, not concentrations. The
parameterizations do not need to know this because `config.py` gives a `mapping` that
says how each species is calculated from the model's variables, and how a value is
converted back:

```python
def concentration(mixing_ratio, air_density):
    return mixing_ratio * air_density


def mixing_ratio(concentration, mixing_ratio, air_density):
    return concentration / air_density


held = define("ozone", PerCell[float], units="mol mol-1")
mapping = {
    species.ozone: Mapped(concentration, [held, variables.air_density], write=mixing_ratio, to=held)
}
```

- `read`, the first argument, is called with the value of each input when a
  parameterization reads the variable.
- `write` is called with the value a parameterization sets, followed by the inputs. What
  it returns is stored in `to`, the model's variable. A `Mapped` without `write` and `to`
  is read-only.
- The model is asked to create `ozone` as a mixing ratio, because that is the variable
  it holds. The concentration is never stored.

A host application with another convention gives another `mapping`, with no change to
the parameterizations.

MICM solves each column on its own, so the results do not depend on how a host
application divides its domain among processes. If MICM does not converge for a column,
the species of that column are left as they were, and the run stops with an error after
the hook. Pass `on_failure="warn"` to `MicmChemistry` to carry on with a warning.

## Aerosols

A mechanism can also describe an aerosol by creating an aerosol state based on the
aerosol representation defined in the mechanism, and then passing the aerosol as an
argument to the chemistry constructor:

```python
aerosol = AerosolState(mechanism)
chemistry = MicmChemistry(mechanism, ..., aerosol=aerosol)
```

`AerosolState` acts as a derived state variable that QUACS parameterizations can use
to interact with the aerosol state. On the host model side, the state of the aerosol
looks like several scalar state variables.

Parameterizations interact with the aerosol state like regular state variables:

```python
dust = aerosol.particles(mineral, {calcium_carbonate: 0.7, sodium_chloride: 0.3})


def emit(column: Column, dust: Particles, amount: float) -> None:
    density = dust.density(1.0e-6, 1.8e-6)
    dust.add_particles(amount, 1.0e-6, 1.8e-6)


state.for_each_column(emit, dust, 2.0e-8)
```

The following functions are how parameterizations interact with the aerosol state:

- `add_particles(amount, min_radius, max_radius)` adds new particles with radii in
  that range [m]. The aerosol distributes the particles across its internal sections/
  modes.
- `density(min_radius, max_radius)` is the density [kg m-3] of the particles of the
  phase with those radii in the grid cell, or of new particles where there are none.

The parameterization requests the particles with `dust.update()`. Like a variable,
the particles can be used in every `for_each_*` operation, wrapped with `above()` or
`below()` in `for_each_interface`, or named by the type of an argument:
`Annotated[Particles, dust]`.

A section takes new particles with its own radii, and a mode takes new particles of
every radius. Where more than one mode carries a phase, the configuration says which
radii each one takes:

```python
aerosol = AerosolState(
    mechanism, mode_radii={accumulation: (0.0, 1.0e-6), coarse: (1.0e-6, math.inf)}
)
```

## Running the Chapman model

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 or later. From the repository
root:

```sh
uv run --extra micm python examples/chapman-model/main.py
```
`--extra micm` installs musica. Add `--compiled` to compile the parameterization
functions with Numba. The results are the same, after a pause while the functions are
compiled.

Ozone forms fastest in the columns with the most sunlight. You should see:
```sh
QUACS Chapman model: 4 columns x 3 levels, 5 timesteps

Domain mean mixing ratios [mol mol-1] after each timestep
  step            O3           O2
     0  1.000000e-06  0.210000000
     1  1.015742e-06  0.209999976
     2  1.031483e-06  0.209999953
     3  1.047225e-06  0.209999929
     4  1.062966e-06  0.209999906
     5  1.078707e-06  0.209999882

Ozone [mol mol-1] after the last timestep, from the model top down
  pressure [Pa]  T [K]  cos(SZA)=0.25  cos(SZA)=0.50  cos(SZA)=0.75  cos(SZA)=1.00
         1250.0  240.0   1.031462e-06   1.062922e-06   1.094381e-06   1.125838e-06
         2500.0  230.0   1.031491e-06   1.062981e-06   1.094471e-06   1.125960e-06
         5000.0  220.0   1.031498e-06   1.062995e-06   1.094493e-06   1.125990e-06
```