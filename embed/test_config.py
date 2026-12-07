# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The configuration file for `test_host.c`: runs every conformance check at hook "step"."""

from quacs import PerCell
from quacs.conformance import VerticalOrderCheck, default_checks


class height(PerCell[float]):
    """Height of a grid cell"""

    units = "m"


parameterizations = [*default_checks(), VerticalOrderCheck(height, increases_upward=True)]
hooks = {"step": [check.name for check in parameterizations]}
names = {height: "z"}
