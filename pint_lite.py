"""Simplified interface to pint physical units package."""

import contextlib
import keyword
import unicodedata
from collections import namedtuple
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import pint
from pint import UndefinedUnitError

with contextlib.suppress(PackageNotFoundError):
    __version__ = version(__name__)


__DEFAULT_UNITS = {
    "long": (
        "ampere",
        "atm",
        "bar",
        "bit",
        "byte",
        "day",
        "gram",
        "hour",
        "inch",
        "joule",
        "kelvin",
        "liter",
        "litre",
        "mHg",
        "meter",
        "metre",
        "minute",
        "mole",
        "newton",
        "pascal",
        "percent",
        "radian",
        "second",
    ),
    "symbol": (
        "A",
        "AU",
        "Hz",
        "J",
        "K",
        "N",
        "Pa",
        "W",
        "b",
        "g",
        "h",
        "l",
        "m",
        "min",
        "mol",
        "rad",
        "s",
    ),
}

__DEFAULT_PREFIXES = (
    "",
    "n",
    "μ",
    "u",
    "m",
    "c",
    "d",
    "da",
    "h",
    "kilo",
    "k",
    "gibi",
    "Gi",
)


def __fake(unit):
    return (1.0 * unit).to_base_units().magnitude


def __quantity(magn, unit):
    return magn * unit


def __is_valid_name(name):
    return (
        name.isidentifier()
        and not keyword.iskeyword(name)
        and unicodedata.is_normalized("NFKD", name)
    )


@lru_cache
def distill(
    ureg: pint.UnitRegistry,
    jit=None,
    add_units=None,
    add_prefixes=None,
    no_defaults=False,
):  # pylint: disable=protected-access
    """Create a lite unit registry using numerical conversion factors.
    The returned registry provides a subset of the Pint UnitRegistry API.

    Args:
        ureg: Standard Pint unit registry used to obtain conversion factors.
        jit: Optional JIT decorator applied to the Quantity constructor.
        add_prefixes: Optional enumerable, e.g., ('quecto',)
        add_units: Optional enumerable, e.g. ('erg',)
        no_defaults: Optional boolean, if True only user-provided prefixes
        and units are considered

    Returns:
        A lite registry whose unit attributes are numerical
        conversion factors relative to base units.

    """
    jit = jit or (lambda x: x)
    prefixes = set() if no_defaults else __DEFAULT_PREFIXES
    if add_prefixes:
        prefixes = set(prefixes).union(set(add_prefixes))

    units = {k: set() for k in __DEFAULT_UNITS} if no_defaults else __DEFAULT_UNITS
    if add_units:
        units = {k: set(v) for k, v in units.items()}
        for u in add_units:
            if u in ureg._units:
                units["symbol"].add(u)
            else:
                raise UndefinedUnitError(u)

    registry = {"dimensionless": 1.0}
    for label, suffixes in (
        ("symbol", ("",)),
        ("long", ("", "s")),
    ):
        for suffix in suffixes:
            for unit in units[label]:
                for prefix in prefixes if ureg._is_multiplicative(unit) else ("",):
                    name = prefix + unit + suffix
                    if __is_valid_name(name):
                        registry[name] = __fake(getattr(ureg, name))

    return namedtuple(
        typename="LiteUnitRegistry", field_names=(*registry.keys(), "Quantity")
    )(**registry, Quantity=jit(__quantity))
