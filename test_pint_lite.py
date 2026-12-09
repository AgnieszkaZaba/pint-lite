"""
test pint_lite expected behaviour with DimensionalAnalysis enabled and with SciPy, Numba
"""

# pylint: disable=invalid-name

import numba
import pytest
import scipy

from pint_lite import UnitAwareRegistry, unit_naive_registry


def test_dimensional_analysis():
    """checks if the dimensional analysis logic throws an error on bogus addition"""

    # arrange
    ureg = unit_naive_registry()
    args = 10, 44

    def test_function(ureg):
        return args[0] * ureg.K + args[1] * ureg.g

    # act
    expected_value = args[0] + args[1] * 0.001

    # assert
    assert test_function(ureg) == expected_value
    with pytest.raises(Exception) as excinfo:
        with UnitAwareRegistry() as ureg:
            test_function(ureg)
    assert "Cannot convert from " in str(excinfo.value)


def test_scipy():
    """checks if a unit-naive code works with SciPy"""
    # arrange
    ureg = unit_naive_registry()
    args = 4, -2

    def f(T, a, b):
        return a / T + b

    expected_root = -args[0] / args[1]

    # act
    def find_root(ureg):
        return scipy.optimize.root_scalar(
            f=f, x0=1 * ureg.K, args=(args[0] * ureg.K**2, args[1] * ureg.K)
        )

    root = find_root(ureg).root

    # assert
    assert root == expected_root

    with pytest.raises(Exception) as excinfo:
        with UnitAwareRegistry() as si:
            find_root(si)
    assert "Cannot convert from " in str(excinfo.value)


def test_numba():
    """checks if the same function works in unit-naive mode with Numba,
    and in unit-aware mode without Numba"""
    # arrange
    ureg = unit_naive_registry()
    arg = 10

    # act
    @numba.jit
    def f(ureg):
        return (arg * ureg.K) ** 2

    # assert
    assert f(ureg) == arg**2

    with UnitAwareRegistry() as ureg:
        assert f.py_func(ureg).check("[temperature]**2")
