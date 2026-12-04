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
  - `InitialComposition` sets the `oxygen` and `ozone` mixing ratios that the chemistry
    starts from.
- `config.py`: the QUACS configuration. It defines the chemical mechanism, sets up
  `quacs.micm.MicmChemistry` to solve it, and says when each parameterization runs.

## Hooks

The Chapman model hands control to QUACS once before the first timestep, and once in
each timestep:

| Hook label           | Parameterizations, in order |
|----------------------|-----------------------------|
| `initial_conditions` | `initial_composition`       |
| `chemistry`          | `air`, `photolysis`, `micm` |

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
    conversion=molar_mixing_ratios(variables.air_density),
)
```

- `species`: the variable for each species of the mechanism. A species requested with
  `own()` is created by the host application, one requested with `update()` must exist
  already, and one requested with `read_only()` is used but not changed.
- `rate_parameters`: a variable or a constant for each rate that the mechanism leaves to
  the host application, such as photolysis rates.
- `temperature` [K], `pressure` [Pa], `air_density` [mol m-3] and `time_step` [s].
- `conversion`: MICM works with concentrations in mol m-3. The species of this model are
  mixing ratios, so the configuration gives the conversion between the two. A host
  application with another convention gives another `Conversion`, with no change to
  QUACS.

MICM solves each column on its own, so the results do not depend on how a host
application divides its domain among processes. If MICM does not converge for a column,
the species of that column are left as they were, and the run stops with an error after
the hook. Pass `on_failure="warn"` to `MicmChemistry` to carry on with a warning.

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
  step            O3             O           O2
     0  1.000000e-06  0.000000e+00  0.210000000
     1  1.015742e-06  4.687583e-12  0.209999976
     2  1.031488e-06  4.767877e-12  0.209999953
     3  1.047234e-06  4.848171e-12  0.209999929
     4  1.062980e-06  4.928462e-12  0.209999906
     5  1.078726e-06  5.008752e-12  0.209999882

Ozone [mol mol-1] after the last timestep, from the model top down
  pressure [Pa]  T [K]  cos(SZA)=0.25  cos(SZA)=0.50  cos(SZA)=0.75  cos(SZA)=1.00
         1250.0  240.0   1.031480e-06   1.062959e-06   1.094436e-06   1.125913e-06
         2500.0  230.0   1.031494e-06   1.062989e-06   1.094482e-06   1.125976e-06
         5000.0  220.0   1.031498e-06   1.062997e-06   1.094495e-06   1.125993e-06
```