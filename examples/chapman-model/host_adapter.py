# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Host adapter for the Chapman model.

The Chapman model stores every variable as a NumPy array in the layout that QUACS
expects, with the surface first: `(NCOLUMNS, NLEVELS)` for `GridShape.CELL` and
`(NCOLUMNS,)` for `GridShape.COLUMN`.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from quacs import VariableSpec
from quacs.array_host import ArrayHostAdapter
from quacs.shapes import GridShape

NCOLUMNS = 4
NLEVELS = 3


class ChapmanHostAdapter(ArrayHostAdapter):
    """Chapman model host adapter.

    The model has three variables of its own: a temperature that rises with height, the
    angle of the sun on each column, and the time step.
    """

    def __init__(
        self,
        ncolumns: int = NCOLUMNS,
        nlevels: int = NLEVELS,
        compiled: bool = True,
    ) -> None:
        super().__init__(ncolumns, nlevels, compiled=compiled)
        self._arrays: dict[str, np.ndarray] = {
            "temperature": np.tile(220.0 + 10.0 * np.arange(nlevels), (ncolumns, 1)),
            "cos_solar_zenith_angle": np.linspace(0.25, 1.0, ncolumns),
            "time_step": np.array(600.0),
        }
        self._shapes: dict[str, GridShape] = {
            "temperature": GridShape.CELL,
            "cos_solar_zenith_angle": GridShape.COLUMN,
            "time_step": GridShape.DOMAIN,
        }

    def grid_shapes(self) -> Mapping[str, GridShape]:
        return self._shapes

    def view(self, host_name: str) -> np.ndarray:
        return self._arrays[host_name]

    def create_variable(self, spec: VariableSpec) -> None:
        self._arrays[spec.name] = np.zeros(self.view_shape(spec.shape, spec.extra_dimension))
        self._shapes[spec.name] = spec.shape
