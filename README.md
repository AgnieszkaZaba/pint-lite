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

def density(ur):
    pressure = 1000 * ur.hPa # default units with prefixes handling
    temperature = ur.Quantity(300, ur.K) 
    dry_air_gas_const = 287.0 * ur.m ** 2 / ur.K / ur.s ** 2
    
    return pressure / temperature / dry_air_gas_const

assert ur.Quantity(1.0, ur.kg / ur.m**3) < density(ur) < ur.Quantity(1.5, ur.kg / ur.m**3)

# The same expressions with unit-aware pint registry and dimensional analysis enabled
assert density(ureg).check('[density]')
```

### SciPy interoperability
The lite registry `ur` can be used with SciPy numerical routines without dimensionality errors:

```python
import pint
import pint_lite
import scipy

ur = pint_lite.distill(pint.UnitRegistry())

sol = scipy.optimize.root_scalar(
    f=lambda t, a, b: a / t + b,
    x0=1 * ur.s,
    args=(10 * ur.s**2, -4 * ur.s)
)
assert sol.converged, sol.flag
```

### Numba/JAX interoperability
The `distill()` function accepts an optional `jit` argument, allowing the `Quantity` 
helper to be adapted to a JIT compiler.

For Numba (and similarly for JAX):
```python
import pint
import pint_lite
import numba

@numba.jit
def f(arg, ureg):
    return arg * ureg.m**2

f(
    arg=10,
    ureg=pint_lite.distill(
        ureg=pint.UnitRegistry(), 
        jit=numba.jit
    )
)
```

## Custom units configuration
The `distill` function can receive additional units and prefixes to be included in the 
 `LiteUnitRegistry`. 
```python
import pint
import pint_lite

ur = pint_lite.distill(
    ureg=pint.UnitRegistry(), 
    add_units=('erg',)
)

dry_air_gas_const = 2.87e6 * ur.erg / ur.g / ur.K
```


### Usage in Jupyter notebooks, including plotting

See the example notebook, demonstrating usage in Jupyter notebooks, including plotting.

 [![preview notebook](https://img.shields.io/static/v1?label=render%20on&logo=github&color=87ce3e&message=GitHub)](https://github.com/open-atmos/pint-lite/blob/main/example.ipynb)
 [![launch on mybinder.org](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/open-atmos/pint-lite.git/main?urlpath=lab/tree/example.ipynb)
 [![launch on Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/open-atmos/pint-lite/blob/main/example.ipynb)



## Development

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

run pytest

```
pytest --markdown-docs
```

