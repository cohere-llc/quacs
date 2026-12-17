# Toy Model Example

A small pure-Python "host model" that runs three toy parameterizations through QUACS.

## Files

- `main.py`: the toy model. It sets up the host adapter and the parameterizations, then
  runs five timesteps.
- `host_adapter.py`: `ToyHostAdapter`, the toy model's host adapter. It builds on
  `quacs.array_host.ArrayHostAdapter`, which provides the operations, so it only has to
  say which variables the toy model has and where they are. The toy model has a grid of
  4 columns by 3 levels (12 grid cells) and four variables of its own: `t_host`,
  `surface_wind_speed`, `cos_solar_zenith_angle`, and `time_step`.
- `variables.py`: defines variables used by the set of parameterizations.
- `parameterizations.py`: three parameterizations that know nothing about the toy model.
  - `HeatingScheme` raises `temperature` in every grid cell, in proportion to the
    sunlight on its column. It records each column's net heating in `column_heating` and
    whether the column is sunlit in `is_daytime`.
  - `OzoneChemistry` calculates the actinic flux at every interface in `actinic_flux`,
    working down each column from the model top, then produces and removes `ozone` in
    every grid cell. It records the flux absorbed in each grid cell in `absorbed_flux`
    and counts its updates to each grid cell in `chemistry_updates`.
  - `SurfaceDeposition` calculates the downward ozone flux at every interface in
    `ozone_flux`: mixing between grid cells, and deposition at the surface using the toy
    model's `surface_wind_speed`. It records the flux at the surface in
    `surface_ozone_flux` and at the model top in `model_top_ozone_flux`.
  - `config.py`: the QUACS configuration for a simulation using the toy host. Defines
    the set of parameterizations and when they run, and maps the parameterization
    variable names to the host namespace, if needed.

## Hooks

The toy model hands control to QUACS at two points in each timestep:

| Hook label        | Parameterizations, in order             |
|-------------------|-----------------------------------------|
| `before_dynamics` | `heating`, `ozone_chemistry`            |
| `after_dynamics`  | `ozone_chemistry`, `surface_deposition` |

Between the two hooks the toy model does its own work, a small cooling of `t_host`.

## Variable Names

QUACS has no standard names. Instead, each set of parameterizations chooses their
own variable names and defines each variable once, as a class, in a common `variables.py`
file, like this:

```python
class temperature(PerCell[float]):
    """Air temperature"""

    units = "K"
```

The base class determines where the variable has values (`PerCell`, `PerInterface`,
`PerSurfaceCell`, `PerModelTopCell`, `PerColumn`, or `PerDomain`) and the type of
its data (`float`, `int`, or `bool`), The name of the class is the name of the
variable, and its docstring is its description. `units` must be set. A class can
also include other properties of a variable, such as molar mass.

A class that sets `hook_scoped = True` defines a variable that only carries values from
one parameterization to the ones that run after it in the same hook. QUACS keeps such
a variable itself, and the host application never sees it. The Chapman model example
uses them for its photolysis rate constants.

A class that sets `extra_dimension` defines a variable with more than one value at each
place, such as one per soil layer in each column. It is the number of values, or
`HOST_SIZED` when the host application decides how many there are. A function reads
and sets them with an index that starts at 0, and can ask how many there are:

```python
class soil_moisture(PerSurfaceCell[float]):
    """Soil moisture, by soil layer from the top down"""

    units = "m3 m-3"
    extra_dimension = HOST_SIZED


def top_layer(column: Column, soil: soil_moisture, top: top_soil_moisture) -> None:
    top.set(soil.get(0))
    deepest = soil.get(soil.size() - 1)
```

A host application built on `ArrayHostAdapter` holds such a variable with the extra
dimension as the last axis of its view.

Each parameterization requests the variables it uses, with the permissions it needs:

```python
@attach_variables(
    [
        variables.temperature.update(),
        variables.cos_solar_zenith_angle.read_only(),
        variables.column_heating.own(),
    ]
)
class MyParameterization:
    def run(self, state: QuacsState) -> None: ...
```

The configuration file can optionally provide a `mapping`, which says how the host
application provides each variable that it does not hold under the name the
parameterizations use. For example, the toy model uses `t_host` for the `temperature`
variable used by the toy set of parameterizations:

```python
mapping = {variables.temperature: "t_host"}
```

A variable that is not in `mapping` has the same name in the host as in the
parameterizations. This way different sets of parameterizations can be swapped into
a host application, just by providing a new configuration file, even if they
use a different set of variable names.

A host application may also hold a property in other units, or as several variables
that the property can be calculated from. The value in `mapping` is then a `Mapped`,
which gives a function of the host application's variables:

```python
def celsius(kelvin):
    return kelvin - 273.15


mapping = {variables.temperature_in_celsius: Mapped(celsius, [host.temperature])}
```

The value is calculated each time a parameterization reads the variable, so the
parameterizations need no code for the host application's conventions. With `write`
and `to`, a parameterization can also set the variable. The
[Chapman model](../chapman-model/README.md) uses this for species that the model holds
as mixing ratios.

## How parameterizations see the grid


When parameterizations need to access host state data, they pass a function to
`state.for_each_cell`, `state.for_each_column` or `state.for_each_interface`. The type
of each argument of the function says which variable it is, and the function reads and
writes the variable with `get()` and `set(value)`:

```python
def heat(
    temperature: variables.temperature,
    cos_solar_zenith_angle: variables.cos_solar_zenith_angle,
    time_step: Annotated[float, variables.time_step],
    heating_rate: float,
) -> None:
    sunlight = max(cos_solar_zenith_angle.get(), 0.0)
    temperature.set(temperature.get() + heating_rate * sunlight * time_step)


state.for_each_cell(heat, heating_rate=self._heating_rate)
```

An argument that is not a variable, like `heating_rate`, is passed by name in the call.
The order of the arguments does not matter.  Column functions receive
the column with a specified selected level. The `step_toward_surface` and
`step_toward_model_top` functions can be used to advance one or more steps at a time
vertically. Functions like `at_model_top` or `at_surface` can be used to determine
the current location of the selected level.

Functions passed to `for_each_cell` and `for_each_column` must follow these rules:

- Use only plain numeric code: arithmetic, `math` functions, `if`, and `while`.
- Capture only plain numbers from the enclosing scope, and only numbers that stay the
  same for the whole run. Copy settings such as `self._rate` into a local variable first.
- Call only plain Python functions that follow these rules, or C functions loaded with
  `ctypes` that have their `argtypes` and `restype` set. Call them with plain numbers
  only. QUACS compiles the Python functions, so they need no decorator. Create C
  functions once, outside the `run()` function.
- Read tables of constants from NumPy arrays that stay the same for the whole run. Do
  not change them.
- Do not keep state between calls or depend on the order of calls.

Values returned by `get()` are plain numbers. Changing one does not change the host
variable; use `set(value)` for that.

A `for_each_cell` function can read a variable that has one value per column in every
grid cell of that column, but cannot set it. Use `for_each_column` to set it.

Interfaces can be accessed (read-only) in `for_each_cell` or `for_each_column`
functions by giving an argument the type `Upper[variables.actinic_flux]` or
`Lower[variables.actinic_flux]`. Similarly, adjacent grid cells can be accessed in
`for_each_interface` functions with `Above[variables.ozone]` or
`Below[variables.ozone]`. These are `None` where there is no such grid cell.

A variable that has one value for the whole domain, such as `time_step`, is passed to
the function as a plain number, so its type is `Annotated[float, variables.time_step]`.

A number given by name in a `for_each_*` call is passed to the function as it is. Pass
a number this way if it can change during a run: a captured number is fixed when the
function is compiled.

Variables that belong together can be passed as one argument with a `VariableGroup`.
The group gives the argument methods of its own, which read and set the variables, so
the function does not depend on which variables there are:

```python
def total(members):
    return members[0].get() + members[1].get()


water = VariableGroup("water", [variables.vapor, variables.liquid], {"total": total})


def check(water):
    if water.total() > 1.0e-3:
        ...


state.for_each_cell(check, water=water)
```

A parameterization requests the variables of a group with `water.read_only()` or
`water.update()`. A group is used like a variable: with `above()` and `below()` in
`for_each_interface`, or named by the type of an argument, `Annotated[Any, water]`.
The particles of an aerosol are passed this way: see `quacs.micm.AerosolState`.

The variables can also be listed in the call, in the order of the function's arguments,
by name or by definition: `state.for_each_cell(heat, "temperature", ...)`. This is for
functions that are made programmatically, where there are no types to read.

The toy host can call each function from a Python loop, or compile it with Numba. The
rules above are what make compiling possible.

A variable's values are `float`, `int` or `bool`, as given its definition.
The host chooses the precision it stores `float` and `int` values with.
`set(value)` needs a value of the variable's type; an `int` is also accepted for a
`float` variable.

## Running the toy model

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 or later. uv can install
Python for you.

From the repository root:

```sh
uv run python examples/toy-model/main.py
```
Add `--compiled` to compile the parameterization functions with Numba. The results are
the same, after a pause while the functions are compiled.

The first run creates a virtual environment and installs QUACS and NumPy into it.

The toy model prints out a domain-average time series, final column averages, and
final vertical interface and mid-point averages. You should see:
```sh
QUACS toy model: 4 columns x 3 levels, 5 timesteps

Domain means after each timestep
  step     T (K)        O3  surface O3 flux
  1     290.0222  0.036713         0.000475
  2     290.0444  0.068574         0.000879
  3     290.0665  0.096257         0.001224
  4     290.0886  0.120335         0.001517
  5     290.1107  0.141296         0.001769

Each column after the last timestep
  column  cos(SZA)  daytime  heating (K)  surface O3 flux  model top O3 flux
  1         0.2500     True       0.3750         0.001765           0.000000
  2         0.5000     True       0.7500         0.001768           0.000000
  3         0.7500     True       1.1250         0.001770           0.000000
  4         1.0000     True       1.5000         0.001772           0.000000

Column 1 after the last timestep, from the model top down
                T (K)        O3  absorbed flux  updates  actinic flux   O3 flux
  model top                                                  1.000000  0.000000
  cell 1     289.1760  0.146376       0.065479       10                        
  interface                                                  0.934521  0.000548
  cell 2     289.1760  0.140898       0.059187       10                        
  interface                                                  0.875334  0.000510
  cell 3     289.1760  0.135797       0.053674       10                        
  surface                                                    0.821660  0.001765
```

## Profiling

QUACS includes a simple profiler that parameterization developers can use to compare
the runtime of a parameterization with and without compilation, and to check that its
functions can be compiled by Numba.

To run the profiler for the toy model's ozone parameterization, run:
```sh
uv run python examples/toy-model/profile_ozone.py
```

The report output from the profiler should look something like this:
```sh
Interpreted
Profile of 'ozone_chemistry' over 50 samples on 10000 grid cells. Times are per-grid-cell.
  mean:                   2.995 us
  standard deviation:     27 ns
  fastest sample:         2.871 us
  slowest sample:         3.028 us
  variables, from lowest to highest across the samples:
                       starting value    ending domain mean
    ozone              0.01846 to 0.993  0.01754 to 0.9448
    actinic_flux       0                 0 to 0.7645
    absorbed_flux      0                 0 to 0.05
    temperature        201.5 to 317.7    201.5 to 317.7
    chemistry_updates  0                 1 to 1
    is_daytime         0 to 1            0 to 1
  functions:
    attenuate (for_each_column): compiles with Numba
    react (for_each_cell): compiles with Numba

Compiled
Profile of 'ozone_chemistry' over 50 samples on 10000 grid cells. Times are per-grid-cell.
  mean:                   8 ns
  standard deviation:     1 ns
  fastest sample:         8 ns
  slowest sample:         17 ns
  variables, from lowest to highest across the samples:
                       starting value    ending domain mean
    ozone              0.01846 to 0.993  0.01754 to 0.9448
    actinic_flux       0                 0 to 0.7645
    absorbed_flux      0                 0 to 0.05
    temperature        201.5 to 317.7    201.5 to 317.7
    chemistry_updates  0                 1 to 1
    is_daytime         0 to 1            0 to 1
  functions:
    attenuate (for_each_column): compiles with Numba
    react (for_each_cell): compiles with Numba

The two runs give the same results. Compiled is 356.0 times as fast as interpreted.
```

## Conformance Tests

For developers integrating QUACS into a new host application, a set of test parameterizations
is included in QUACS that can be used to determine whether the integration is working
properly.

For the toy model, this check is in `examples/toy-model/check_host.py`. To run the tests, run:
```sh
uv run python examples/toy-model/check_host.py
```

You should see the following report indicating a successful integration:
```sh
QUACS conformance: 41 of 41 checks passed.
  PASS canonical_name_map: every host name it gives is a variable in grid_shapes
  PASS view: returns the host application's own memory, which can be written to
  PASS quacs_check_cell_visits: is zero or False before the check has run
  PASS quacs_check_cell_flag: is zero or False before the check has run
  PASS quacs_check_cell_value: is zero or False before the check has run
  PASS quacs_check_cell_tag: is zero or False before the check has run
  PASS quacs_check_level: is zero or False before the check has run
  PASS quacs_check_depth: is zero or False before the check has run
  PASS quacs_check_column_levels: is zero or False before the check has run
  PASS quacs_check_column_swept: is zero or False before the check has run
  PASS quacs_check_surface: is zero or False before the check has run
  PASS quacs_check_model_top: is zero or False before the check has run
  PASS quacs_check_interface_number: is zero or False before the check has run
  PASS quacs_check_interface_cell: is zero or False before the check has run
  PASS quacs_check_neighbors: is zero or False before the check has run
  PASS quacs_check_is_boundary: is zero or False before the check has run
  PASS quacs_check_cell_interfaces: is zero or False before the check has run
  PASS quacs_check_fixed_cell: is zero or False before the check has run
  PASS quacs_check_fixed_interface: is zero or False before the check has run
  PASS quacs_check_fixed_column: is zero or False before the check has run
  PASS quacs_check_tracer: is zero or False before the check has run
  PASS quacs_check_cell_visits: every grid cell is visited once per run and keeps its value between runs
  PASS quacs_check_cell_flag: a bool variable holds what it was set to
  PASS quacs_check_cell_value: a float variable holds a fraction, and a local scalar reaches the function
  PASS quacs_check_cell_tag: a grid cell reads the variables of its own column
  PASS quacs_check_level: a column that starts at the surface steps upward
  PASS quacs_check_depth: a column that starts at the top steps downward
  PASS quacs_check_column_levels: a column has every level of the grid
  PASS quacs_check_column_swept: every column is visited
  PASS quacs_check_surface: select_surface_cell selects the lowest grid cell
  PASS quacs_check_model_top: select_model_top selects the highest grid cell
  PASS quacs_check_interface_number: upper() and lower() name the interfaces of the selected grid cell
  PASS quacs_check_interface_cell: a column that starts at the surface steps upward
  PASS quacs_check_neighbors: above() and below() name the grid cells next to an interface
  PASS quacs_check_is_boundary: only the surface and the model top are missing a grid cell
  PASS quacs_check_cell_interfaces: a grid cell reads its own upper and lower interfaces
  PASS quacs_check_read_only: setting a variable of the wrong shape raises ReadOnlyVariableError
  PASS quacs_check_fixed_cell: is not changed by a function that is not allowed to set it
  PASS quacs_check_fixed_interface: is not changed by a function that is not allowed to set it
  PASS quacs_check_fixed_column: is not changed by a function that is not allowed to set it
  PASS quacs_check_tracer: a transported variable that starts uniform stays uniform
```