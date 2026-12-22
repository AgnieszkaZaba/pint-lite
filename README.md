# pint-lite
Lite interface to the [Pint](https://pint.readthedocs.io/en/stable/) physical units package 
  aimed at interoperability with SciPy and Numba/JAX.

The goal of the project is to provide unit-aware and unit-naive modes of execution 
  for code that uses SciPy and/or Numba.
As a result, the same unit-friendly codebase can be used for unit-aware plotting and testing,
  while unit-naive execution can be used for number crunching.

Usage of units helps in:
- code readability: physical quantities are easier to understand when their units are explicit.
- unit testing: dimensional correctness can be checked during development and testing.
- prefix handling: convenient support for nano-, micro-, milli-, kilo-, and other prefixes.
- unit conversions: consistent conversion between different representations of physical quantities.

Please note, that the lite registry does not perform dimensional analysis 
(yielding a unit-naive mode of execution, e.g., for Numba or SciPy interoperability). 
However, since its interface mimics Pint.UnitRegistry, the same code can also be used with 
a genuine registry (yielding a unit-aware mode of execution, e.g. for unit testing).

## Installation
Install the package using pip:
```bash
pip install pint-lite
```

## Usage
We present usage of the package in a form of code snippets with tests and assertions 
embedded in this README.md file.
The code fences presented here are tested with `pytest --markdown-docs`. 
See [section Development](#development), for more information.

### Basic usage

Import `pint` and `pint_lite` packages and create two registries:
- `ureg = pint.UnitRegistry()` retains Pint quantities and dimensional analysis
- `ur = pint_lite.distill(ureg)` is a distilled version of pint registry that
  provides numerical conversion factors to base units, stores floats in `namedtuple`.

Variables with units can be defined using multiplication or the `Quantity` method 
 (analoguous to `Pint`):

```python
import pint

import pint_lite

ureg = pint.UnitRegistry()
ur = pint_lite.distill(ureg)


def density(si):
    """Calculate dry air density using unit registry `si`
    with arbitrary chosen environmental setting.
    """
    pressure = 1000 * si.hPa
    temperature = si.Quantity(300, si.K)
    dry_air_gas_const = 287.0 * si.m ** 2 / si.K / si.s ** 2

    return pressure / temperature / dry_air_gas_const


assert 1.0 * ur.kg / ur.m ** 3 < density(ur) < 1.5 * ur.kg / ur.m ** 3

# The same expressions with unit-aware pint registry and dimensional analysis enabled
assert density(ureg).check("[density]")
```

### SciPy interoperability
The lite registry `ur` can be used with SciPy numerical routines, i.e., `scipy.optimize.root`, 
`scipy.integrate.solve_ivp`, `scipy.fft.fft`, and many more that require arguments to be floats,
and passing `pint.Quantity` yields `pint.errors.DimensionalityError`.


```python
import pint
import scipy

import pint_lite


def try_to_solve(si):
    """Find root of the simple function with physical units."""
    return scipy.optimize.root_scalar(
        f=lambda t, a, b: a / t + b, x0=1 * si.s, args=(10 * si.s**2, -4 * si.s)
    )


ureg = pint.UnitRegistry()
try:
    try_to_solve(si=ureg)
except pint.errors.DimensionalityError as err:
    print(err)

sol = try_to_solve(si=pint_lite.distill(ureg))
assert sol.converged, sol.flag
```

### Numba/JAX interoperability
When trying to compile function that takes `pint.Quantity` as argument 
or uses physical units, it yields

The `distill()` function accepts an optional `jit` argument, allowing the `Quantity` 
helper to be adapted to a JIT compiler.

For Numba (and similarly for JAX):
```python
import numba
import pint

import pint_lite

jit = numba.jit

@jit
def f(arg, si):
    """Arbitrary calculation with physical units."""
    return arg * si.m**2


ureg = pint.UnitRegistry()

try:
    f(arg=10, si=ureg)
except numba.core.errors.TypingError as err:
    print(err)


f(arg=10, si=pint_lite.distill(ureg, jit=jit))
```

### Custom units configuration
The `distill()` function can receive additional units (`add_units`) and prefixes (`add_prefixes`)
to be included in the`LiteUnitRegistry`. 
```python
import pint

import pint_lite

ur = pint_lite.distill(ureg=pint.UnitRegistry(), add_units=("erg",))

dry_air_gas_const = 2.87e6 * ur.erg / ur.g / ur.K
```


### Example in Jupyter Notebook
For the example, how to combine unit-aware and naive modes, see notebook:

 [![preview notebook](https://img.shields.io/static/v1?label=render%20on&logo=github&color=87ce3e&message=GitHub)](https://github.com/open-atmos/pint-lite/blob/main/example.ipynb)
 [![launch on mybinder.org](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/open-atmos/pint-lite.git/main?urlpath=lab/tree/example.ipynb)
 [![launch on Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/open-atmos/pint-lite/blob/main/example.ipynb)



## [Development](#sec-development)

Clone repository and install dependencies in the editable mode

```
git clone git@github.com:open-atmos/pint-lite.git
cd pint-lite
pip install -e .
```

For local testing and CI purposes, additional dependencies are available. 
Install them using flags `dev` and/or `CI_version_pins`:

```
pip install -e ".[dev,CI_version_pins]"
```

In order to run tests included in this repository, you can use `pytest`. 
To run and test code inside the documentation (i.e., this `README.md` file), 
install [pytest-markdown-docs package](https://pypi.org/project/pytest-markdown-docs/)
and run `pytest` with the correct flag:

```
pytest --markdown-docs
```

### Contribution
You're welcome to contribute to the project! 
Any human feedback is welcome (PR, issue, comment)!
