# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Chapman model driver.

Run from the repository root with:
    uv run --extra micm python examples/chapman-model/main.py [--compiled]
"""

from __future__ import annotations

import sys

from host_adapter import NCOLUMNS, NLEVELS, ChapmanHostAdapter

from quacs import Runtime

try:
    import config
except ImportError as error:
    sys.exit(
        f"The Chapman model needs the musica package ({error}).\n"
        f"Run it with: uv run --extra micm python examples/chapman-model/main.py"
    )

NUM_TIMESTEPS = 5


def domain_means(step: int, host: ChapmanHostAdapter) -> str:
    return (
        f"  {step:4d}  {host.view('ozone').mean():.6e}  "
        f"{host.view('atomic_oxygen').mean():.6e}  {host.view('oxygen').mean():.9f}"
    )


def main() -> None:
    host = ChapmanHostAdapter(compiled="--compiled" in sys.argv)
    runtime = Runtime(host, config.parameterizations, config.hooks)
    host.allocate_registered_variables(runtime.register_variables())

    runtime.run_hook("initial_conditions")
    means = [domain_means(0, host)]
    for step in range(1, NUM_TIMESTEPS + 1):
        runtime.run_hook("chemistry")
        means.append(domain_means(step, host))

    print(f"QUACS Chapman model: {NCOLUMNS} columns x {NLEVELS} levels, {NUM_TIMESTEPS} timesteps")
    print("\nDomain mean mixing ratios [mol mol-1] after each timestep")
    print("  step            O3             O           O2")
    print("\n".join(means))
    print("\nOzone [mol mol-1] after the last timestep, from the model top down")
    cos_sza = host.view("cos_solar_zenith_angle")
    print("  pressure [Pa]  T [K]  " + "  ".join(f"cos(SZA)={value:.2f}" for value in cos_sza))
    for level in reversed(range(NLEVELS)):
        ozone = "  ".join(f"{value:13.6e}" for value in host.view("ozone")[:, level])
        pressure, temperature = host.view("pressure")[0, level], host.view("temperature")[0, level]
        print(f"  {pressure:13.1f}  {temperature:5.1f}  {ozone}")


if __name__ == "__main__":
    main()
