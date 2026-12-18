# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The Chapman mechanism, which forms ozone from oxygen in sunlight:

    O2 + light -> O + O
    O + O2 + M -> O3 + M
    O3 + light -> O + O2
    O + O3     -> O2 + O2

The mechanism is defined with the Python API of musica. QUACS is not used here.
"""

from __future__ import annotations

import musica.mechanism_configuration as mc
from species import O2, O3, M, O, gas

# MICM works in mol m-3. Rate constants are usually published in molecule cm-3.
PER_MOLE = 6.02214076e23 * 1.0e-6  # cm3 molecule-1 to m3 mol-1

# The names of the photolysis reactions. MICM takes the rate constant of each from a
# rate parameter with the name "PHOTO.<reaction>".
OXYGEN_PHOTOLYSIS = "O2"
OZONE_PHOTOLYSIS = "O3"

mechanism = mc.Mechanism(
    name="Chapman",
    species=[O, O2, O3, M],
    phases=[gas],
    reactions=[
        mc.Photolysis(name=OXYGEN_PHOTOLYSIS, reactants=[O2], products=[(O, 2)], gas_phase=gas),
        mc.Arrhenius(
            name="O+O2",
            A=6.0e-34 * PER_MOLE**2,
            B=-2.4,
            reactants=[O, O2, M],
            products=[O3, M],
            gas_phase=gas,
        ),
        mc.Photolysis(name=OZONE_PHOTOLYSIS, reactants=[O3], products=[O, O2], gas_phase=gas),
        mc.Arrhenius(
            name="O+O3",
            A=8.0e-12 * PER_MOLE,
            C=-2060.0,
            reactants=[O, O3],
            products=[(O2, 2)],
            gas_phase=gas,
        ),
    ],
)
