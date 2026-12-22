"""Test pint_lite expected behaviour."""

import jax
import numba
import pint
import pytest
import scipy
from pint.errors import DimensionalityError, UndefinedUnitError

from pint_lite import __DEFAULT_PREFIXES, __DEFAULT_UNITS, __is_valid_name, distill

ureg = pint.UnitRegistry()


def test_dimensional_analysis():
    """Checks if the dimensional analysis logic throws an error on bogus addition."""

    def test_function(si):
        """Bogus calculation to test dimensional analysis check."""
        return 10 * si.K + 44.4 * si.g

    assert test_function(distill(ureg)) == 10 + 44.4 * 0.001
    with pytest.raises(DimensionalityError):
        test_function(ureg)


def test_scipy():
    """Checks if a unit-naive code works with SciPy."""
    # arrange
    ur = distill(ureg)
    args = 4, -2

    def f(t, a, b):
        return a / t + b

    expected_root = -args[0] / args[1]

    # act
    def find_root(si):
        return scipy.optimize.root_scalar(
            f=f, x0=1 * si.s, args=(args[0] * si.s**2, args[1] * si.s)
        )

    root = find_root(ur).root

    # assert
    assert root == expected_root

    with pytest.raises(DimensionalityError):
        find_root(ureg)


@pytest.mark.parametrize(
    ("compiler", "kwargs"),
    [
        (numba, {}),
        (jax, {"static_argnums": (1,)}),
    ],
)
def test_jit(compiler, kwargs):
    """Checks if the same function works in unit-naive mode with Numba and JAX,
    and in unit-aware mode.
    """
    # arrange
    ur = distill(
        ureg, compiler.jit, no_defaults=True, add_prefixes=("c",), add_units=("m",)
    )

    def f(arg, si):
        return (si.Quantity(arg, si.cm)) ** 2

    # act
    f_jit = compiler.jit(f, **kwargs)

    # assert
    for _ in range(4):
        assert f_jit(2, ur) == 4 * 1e-4
    assert f(5, ureg).check("[length]**2")


def test_default_units():
    """Test if float values in unit-naive registry match magnitudes
    in the pint unit-aware registry when converted to base units.
    """
    ur = distill(ureg)

    for unit_name, value in zip(ur._fields, ur):
        if unit_name == "Quantity":
            continue

        assert value == ureg.Quantity(1, getattr(ureg, unit_name)).to_base_units().m


def test_custom_configuration():
    """Test simple custom configuration without default units."""
    prefixes = ("m", "k", "", "milli", "kilo")
    units = ("m", "s", "meter", "second")

    ur = distill(ureg, add_units=units, add_prefixes=prefixes, no_defaults=True)

    assert ur.mm == pytest.approx(1e-3)  # pylint: disable=no-member
    assert ur.km == pytest.approx(1e3)  # pylint: disable=no-member
    assert ur.m == pytest.approx(1.0)  # pylint: disable=no-member
    assert ur.ms == pytest.approx(1e-3)  # pylint: disable=no-member


def test_dimensionless():
    """Test dimensionless is in registry."""
    ur = distill(ureg)
    test_value = 10

    assert ur.dimensionless == 1.0
    assert test_value * ur.dimensionless == test_value


@pytest.mark.parametrize("invalid_key", ["as", "in"])
def test_units_with_invalid_keys_removed(invalid_key):
    """Test if adding units with invalid keys still create registry
    but without this invalid keys.
    """
    ur = distill(
        ureg,
        add_units=("s", "in"),
        add_prefixes=("", "a"),
        no_defaults=True,
    )

    with pytest.raises(AttributeError):
        getattr(ur, invalid_key)


def test_wrong_unit_name():
    """Test adding wrong unit to the registry."""
    with pytest.raises(UndefinedUnitError):
        distill(
            ureg,
            add_units=("sekunda",),
            add_prefixes=("",),
            no_defaults=True,
        )


def test_multiple_entry():
    """Test is units added multiple times not generate repetitions."""
    units = ("s", "s")
    prefixes = ("", "m", "p")
    ur = distill(
        ureg,
        add_units=units,
        add_prefixes=prefixes,
        no_defaults=True,
    )

    assert len(ur) == len(set(units)) * len(set(prefixes)) + 2


@pytest.mark.parametrize("key", ["symbol", "long"])
def test_deafults_sorted(key):
    """Sanity check if default units are defined
    alphabetically for readability of the documentation.
    """
    assert __DEFAULT_UNITS[key] == tuple(sorted(__DEFAULT_UNITS[key]))


def test_no_repetition_in_default_units():
    """Sanity test if default units not defined multiple times."""
    symbol = __DEFAULT_UNITS["symbol"]
    long = __DEFAULT_UNITS["long"]
    assert len(set(symbol)) == len(symbol)
    assert len(set(long)) == len(long)
    assert len(set(symbol) & set(long)) == 0


@pytest.mark.parametrize("unit", [*__DEFAULT_UNITS["symbol"], *__DEFAULT_UNITS["long"]])
@pytest.mark.parametrize("prefix", __DEFAULT_PREFIXES)
def test_defaults_valid(unit, prefix):
    """Test validity of names."""
    assert __is_valid_name(unit + prefix)
    assert __is_valid_name(unit + prefix + "s")


def test_all_units_and_prefixes():
    """Test adding all units and prefixes from pint.UnitRegistry()."""
    distill(
        ureg,
        add_units=tuple(ureg._units.keys()),  # pylint: disable=protected-access
        add_prefixes=tuple(ureg._prefixes.keys()),  # pylint: disable=protected-access
        no_defaults=True,
    )
