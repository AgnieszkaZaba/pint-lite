"""
simplified interface to pint physical units package
"""

from collections import namedtuple
from importlib.metadata import PackageNotFoundError, version

import pint

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # package is not installed
    pass

UNITS = {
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

PREFIXES = {
    "short": ("n", "u", "m", "c", "d", "", "h", "k"),
    "long": ("nano", "micro", "milli", "centi", "deci", "", "hecto", "kilo"),
}

_PINT_UREG = pint.UnitRegistry()


def _fake(unit):
    return (1.0 * unit).to_base_units().magnitude


def unit_naive_registry(ureg=_PINT_UREG, prefixes=None, units=None):
    """a mock of pint.UnitRegistry() with a subset of the API, but working on pure floats"""
    if prefixes is None:
        prefixes = PREFIXES
    if units is None:
        units = UNITS

    self = {"dimensionless": 1.0}
    for prefix in prefixes["short"]:
        for unit in units["short"]:
            name = prefix + unit
            self[name] = _fake(getattr(ureg, name))

    for prefix in prefixes["long"]:
        for unit in units["long"]:
            name = prefix + unit
            self[name] = _fake(getattr(ureg, name))
            self[name + "s"] = _fake(getattr(ureg, name + "s"))

    return namedtuple(typename="FakeUnitRegistry", field_names=self.keys())(**self)


_UREG = unit_naive_registry(_PINT_UREG)


class UnitAwareRegistry:  # pylint: disable=global-statement
    """context manager enabling true Pint unit checks"""

    def __enter__(*_):  # pylint: disable=no-self-argument
        global _UREG
        _UREG = _PINT_UREG
        return _UREG

    def __exit__(*_):  # pylint: disable=no-self-argument
        global _UREG
        _UREG = unit_naive_registry(_PINT_UREG)
