# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The QUACS configuration of the Chapman model."""

from __future__ import annotations

import variables as var
from mechanism import Chapman
from parameterizations import Air, InitialComposition, Photolysis

from quacs.micm import molar_mixing_ratios

chemistry = Chapman("chapman", molar_mixing_ratios(var.air_density))

hooks = {
    "initial_conditions": [InitialComposition()],
    "chemistry": [Air(), Photolysis(), chemistry],
}
