# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Material library dictionary

Format (non-conductive)::

    {'material key': [eps_r, mu_r]}

Format (conductive)::

    {'material key': [eps_r, mu_r, sigma[S/m]]}

Material keys use lower case only. Permittivity and permeability are relative
to vacuum: eps = eps_r * eps_0 and mu = mu_r * mu_0. Conductivity is in S/m.
"""

import numpy as np

# Material treatments of the STL solids and the background. Surface
# impedance walls ("sibc") are not supported yet.
VALID_MATERIAL_TYPES = ("normal", "pec")

# fmt: off
material_lib = {
    'pec' : [np.inf, 1.],

    'vacuum' : [1.0, 1.0],

    'dielectric' : [10., 1.0],

    'lossy metal' : [10, 1.0, 10],

    'copper' : [5.8e+07, 1.0, 5.8e+07],

    'berillium' : [2.5e+07, 1.0, 2.5e+07],

    'stainless steel' : [1.4e+06, 1.0, 1.4e+06],
}

material_colors = {
    'pec' : 'white',

    'vacuum' : 'tab:blue',

    'dielectric' : 'tab:green',

    'lossy metal' : 'tab:orange',

    'copper' : [0.82745099, 0.698039, 0.49019599],

    'berillium' : [0.82745099, 0.698039, 0.49019599],

    'stainless steel' : 'silver',

    'martensite' : [0.,1.,1.],

    'other' : 'cyan',
}
# fmt: on


def material_values(material):
    """
    Relative permittivity, relative permeability and conductivity
    [eps_r, mu_r, sigma] of a material: a key of ``material_lib`` or a
    sequence [eps_r, mu_r] or [eps_r, mu_r, sigma] (sigma 0 if missing).
    """
    if isinstance(material, str):
        if material.lower() not in material_lib:
            raise ValueError(f"Unknown material {material!r}.")
        material = material_lib[material.lower()]
    values = [float(value) for value in material]
    if len(values) not in (2, 3):
        raise ValueError(
            f"A material needs [eps_r, mu_r] or [eps_r, mu_r, sigma], got {material!r}."
        )
    return values + [0.0] * (3 - len(values))


def inferred_material_type(material):
    """
    Material type a material implies: "pec" for eps_r = inf, else
    "normal".
    """
    return "pec" if np.isinf(material_values(material)[0]) else "normal"
