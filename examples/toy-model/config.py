# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The QUACS configuration of the toy model.

Defines the parameterizations and when to run them for a simulation.

This is the one file that is aware of the host model and parameterization details.

Hooks are embedded in the host application with string labels. Each hook in the host
application must be included in `hooks` even if no parameterizations are run for them.
Parameterizations for each hook are run in the order specified here.

`mapping` says how the host application provides each variable that it does not hold
under the name the parameterizations use. Here the host application has the temperature
under another name. If the host and parameterization variable names all match, `mapping`
need not be defined.
"""

from __future__ import annotations

import variables
from parameterizations import HeatingScheme, OzoneChemistry, SurfaceDeposition

hooks = {
    "before_dynamics": [HeatingScheme(), OzoneChemistry()],
    "after_dynamics": [OzoneChemistry(), SurfaceDeposition()],
}

mapping = {variables.temperature: "t_host"}
