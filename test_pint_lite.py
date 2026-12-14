"""
test pint_lite expected behaviour with DimensionalAnalysis enabled and with SciPy, Numba
"""

# pylint: disable=invalid-name

import jax
import numba
import pint
import pytest
import scipy

from pint_lite import distill

ureg = pint.UnitRegistry()


def test_dimensional_analysis():
    """checks if the dimensional analysis logic throws an error on bogus addition"""

    # arrange
    ur = distill(ureg)
    args = 10, 44

    def test_function(si):
        return args[0] * si.K + args[1] * si.g

    # act
    expected_value = args[0] + args[1] * 0.001

    # assert
    assert test_function(ur) == expected_value

    with pytest.raises(Exception) as excinfo:
        test_function(ureg)
    assert "Cannot convert from " in str(excinfo.value)


def test_scipy():
    """checks if a unit-naive code works with SciPy"""
    # arrange
    ur = distill(ureg)
    args = 4, -2

    def f(T, a, b):
        return a / T + b

    expected_root = -args[0] / args[1]

    # act
    def find_root(si):
        return scipy.optimize.root_scalar(
            f=f, x0=1 * si.K, args=(args[0] * si.K**2, args[1] * si.K)
        )

    root = find_root(ur).root

    # assert
    assert root == expected_root

    with pytest.raises(Exception) as excinfo:
        find_root(ureg)
    assert "Cannot convert from " in str(excinfo.value)


@pytest.mark.parametrize(
    "compiler, kwargs", ((numba, {}), (jax, {"static_argnums": (1,)}))
)
def test_jit(compiler, kwargs):
    """checks if the same function works in unit-naive mode with Numba and JAX,
    and in unit-aware mode"""
    # arrange
    ur = distill(ureg, compiler.jit)

    def f(arg, si):
        return (si.Quantity(arg, si.cm)) ** 2

    # act
    f_jit = compiler.jit(f, **kwargs)

    # assert
    assert f_jit(2, ur) == 4 * 1e-4
    assert f(5, ureg).check("[length]**2")


def test_default_units():
    """test if float values in unit-naive registry match magnitudes
    in the pint unit-aware registry when converted to base units"""
    ur = distill(ureg)

    for unit_name, value in zip(ur._fields, ur):
        if unit_name == "Quantity":
            continue

        assert value == ureg.Quantity(1, getattr(ureg, unit_name)).to_base_units().m
