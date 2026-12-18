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

QUACS and [MUSICA](https://github.com/NCAR/musica), which contains MICM, do not depend
on each other. This example shows how a parameterization connects them. It needs the
`musica` package, which the `examples` extra of QUACS installs. See the
[toy model](../toy-model/README.md) for an introduction to QUACS that needs nothing
extra.

## Files

- `main.py`: the Chapman model. It sets up the host adapter and the parameterizations,
  sets the initial conditions, then runs five timesteps.
- `host_adapter.py`: `ChapmanHostAdapter`, the model's host adapter. The model has a
  grid of 4 columns by 3 levels and three variables of its own: `temperature`,
  `cos_solar_zenith_angle`, and `time_step`.
- `variables.py`: defines the variables used by the parameterizations.
- `species.py`: defines the chemical species, for MICM and as variables of the model.
- `mechanism.py`: defines the Chapman mechanism with the Python API of musica.
- `chemistry.py`: `ChapmanChemistry`, the parameterization that solves the mechanism
  with MICM.
- `parameterizations.py`: three parameterizations that set what the model does not have.
  - `Air` sets the `pressure` and `air_density` of every grid cell.
  - `Photolysis` sets `oxygen_photolysis_rate` and `ozone_photolysis_rate`, in
    proportion to the sunlight on each column.
  - `InitialComposition` sets the `oxygen` and `ozone` concentrations that the chemistry
    starts from.
- `config.py`: the QUACS configuration. It says when each parameterization runs, and
  how the model holds the species.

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

    units = "s-1"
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

## How the chemistry is solved

`ChapmanChemistry`, in `chemistry.py`, connects QUACS to MICM in three steps.

**1. It builds a solver with musica.** The mechanism is defined in `mechanism.py` with
the Python API of musica. Nothing in it is specific to QUACS, and the solver can have
any solver type and solver parameters:

```python
mechanism = mc.Mechanism(name="Chapman", species=[O, O2, O3, M], phases=[gas], reactions=[...])
solver = musica.MICM(mechanism=mechanism, solver_type=musica.SolverType.rosenbrock)
```

**2. It wraps the memory of the solver in local variables.** The solver makes a state
with one grid cell for each level of a column. musica gives views of the memory of that
state, and a `LocalVariable` lets a column function read and set one variable in it:

```python
micm_state = solver.create_state(nlevels)
concentrations = micm_state.get_concentrations_view()
species_index = micm_state.get_species_ordering()

memory = LocalMemory(concentrations)
micm_ozone = LocalVariable(concentrations[:, species_index["ozone"], :], memory)
```

MICM holds the values of a variable in blocks of grid cells, which is one of the layouts
that a local variable can have. MICM can also move the concentrations in memory during a
solve. The `LocalMemory` holds where they are, so that the local variables follow them.

**3. Its column function copies a column in, solves it, and copies the results out.**
The function receives the local variables like the variables of the model:

```python
def solve_column(column, ozone: species.ozone, ..., micm_ozone: Variable, ..., failures, time_step):
    while True:
        micm_ozone.set(ozone.get())
        ...
        if column.at_model_top():
            break
        column.step_toward_model_top()

    if solve(solver_address, state_address, time_step, concentrations_slot) != CONVERGED:
        failures.set(failures.get() + 1)
        return

    while True:
        ozone.set(micm_ozone.get())
        ...
        if column.at_surface():
            break
        column.step_toward_surface()


state.for_each_column(solve_column, micm_ozone=micm_ozone, ..., failures=failures)
```

`solve` is a C function of musica that takes only numbers: the addresses of the solver
and the state, the time step, and where to store the address of the concentrations
after the solve. A function that QUACS applies can call such a function, whether QUACS
compiles it or not.

The variable of each species is its concentration [mol m-3], which is what MICM works
with.

`ChapmanChemistry` is written for this one mechanism. A set of parameterizations with
more mechanisms has one general parameterization in its place, which is given a solver
and the variable for each species. See `MicmChemistry` in
[duck-soup](https://github.com/cohere-llc/duck-soup), which also has the state of an
aerosol for parameterizations to add particles to.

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
the species of that column are left as they were, and `ChapmanChemistry` raises an error
after the other columns are solved.

## Running the Chapman model

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 or later. From the repository
root:

```sh
uv run --extra examples python examples/chapman-model/main.py
```
`--extra examples` installs musica. Add `--compiled` to compile the parameterization
functions with Numba. The results are the same, after a pause while the functions are
compiled.

The example uses views of the state of a solver and a solve function that the last
release of musica (0.19.0) does not have yet. Until a release has them, `pyproject.toml`
tells uv to build musica from a development branch. The first run then needs a C++
compiler and CMake, and takes about a minute longer.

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