"""
simplified interface to pint physical units package
"""

from collections import namedtuple
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import pint

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # package is not installed
    pass

__DEFAULT_UNITS = {
    "long": (
        "meter",
        "metre",
        "gram",
        "mole",
        "joule",
        "kelvin",
        "second",
        "minute",
        "day",
        "pascal",
        "liter",
        "litre",
        "hour",
        "newton",
        "bar",
        "atm",
        "inch",
        "permille",
        "percent",
        "cc",
        "psi",
        "mHg",
    ),
    "short": (
        "b",
        "m",
        "g",
        "Hz",
        "mol",
        "J",
        "K",
        "s",
        "min",
        "Pa",
        "l",
        "h",
        "N",
        "W",
        "mHg",
    ),
}

__DEFAULT_PREFIXES = {
    "short": ("n", "u", "m", "c", "d", "", "h", "k"),
    "long": ("nano", "micro", "milli", "centi", "deci", "", "hecto", "kilo"),
}


def __fake(unit):
    return (1.0 * unit).to_base_units().magnitude


def Quantity(magn, unit):
    return magn * unit


@lru_cache()
def distill(ureg: pint.UnitRegistry, jit=None, prefixes=None, units=None):
    """returns a mock of pint.UnitRegistry() with a subset of the API, but working on pure floats"""

    jit = jit or (lambda x: x)
    if prefixes is None:
        prefixes = __DEFAULT_PREFIXES
    if units is None:
        units = __DEFAULT_UNITS

    registry = {"dimensionless": 1.0}
    for prefix in prefixes["short"]:
        for unit in units["short"]:
            name = prefix + unit
            registry[name] = __fake(getattr(ureg, name))

    for prefix in prefixes["long"]:
        for unit in units["long"]:
            name = prefix + unit
            registry[name] = __fake(getattr(ureg, name))
            registry[name + "s"] = __fake(getattr(ureg, name + "s"))

    return namedtuple(
        typename="LiteUnitRegistry", field_names=(*registry.keys(), "Quantity")
    )(**registry, Quantity=jit(Quantity))
