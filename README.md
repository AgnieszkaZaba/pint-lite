# pint-lite
Lightweight interface to the [Pint](https://pint.readthedocs.io/en/stable/) physical units package 
  aimed at interoperability with SciPy and Numba/JAX.

The goal of the project is to provide unit-aware and unit-naive modes of execution 
  for code that uses SciPy and/or Numba.
As a result, the same unit-friendly codebase can be used for unit-aware plotting and testing,
  while unit-naive execution can be used for number crunching.

Usage of units helps in:
- Code readability: Physical quantities are easier to understand when their units are explicit.
- Unit testing: Dimensional correctness can be checked during development and testing.
- SI prefix handling: Convenient support for nano-, micro-, milli-, kilo-, and other prefixes.
- Unit conversions: Consistent conversion between different representations of physical quantities.

The lite registry does not perform dimensional analysis. 
The user is responsible for maintaining dimensional consistency in unit-naive mode.

## Installation

Install the package using pip:
```bash
pip install pint-lite
```

## Usage

### Basic usage

1. Import packages:
```python
import pint, pint_lite
```

2. Create a standard unit registry `ureg` using Pint:
```python
ureg = pint.UnitRegistry()
```

3. Create lite registry `ur` using `distill`:
```python
ur = pint_lite.distill(ureg, jit=None, prefixes=None, units=None)
```

The two registries provide different execution modes:
- `ureg` retains Pint quantities and dimensional analysis
- `ur` provides numerical conversion factors to base units.

Create variables with units using the `Quantity` method or multiplication:
```python
pressure = 1000 * ur.hPa
temperature = ur.Quantity(300, ur.K)
dry_air_gas_const = 2.87e6 * ur.erg / ur.g / ur.K

density = pressure / temperature / dry_air_gas_const

assert ur.Quantity(1.0, ur.kg / ur.m**3) < density < ur.Quantity(1.5, ur.kg / ur.m**3)
```

The same expressions can be evaluated using the standard Pint registry, 
with dimensional analysis enabled.


### SciPy interoperability
The lite registry `ur` can be used with SciPy numerical routines without dimensionality errors.
For example:
```python
import scipy

def f(T, a, b):
    return a / T + b

scipy.optimize.root_scalar(
    f=f, 
    x0=1 * ur.K, 
    args=(1 * ur.K**2, 1 * ur.K)
)
```
The same function can also be evaluated with the standard Pint registry. 
In that case, dimensional inconsistencies are detected by Pint (see test_pint_lite.py).

### Numba/JAX interoperability
The `distill()` function accepts an optional `jit` argument, allowing the `Quantity` 
helper to be adapted to a JIT compiler.

For Numba (and similarly for JAX):
```python
import numba

ur = pint_lite.distill(ureg, jit=numba.jit)

@numba.jit
def f(arg, ureg):
    return arg * ureg.m**2

f(10, ur)
```



### Usage in Jupyter notebooks, including plotting

See the example notebook, demonstrating usage in Jupyter notebooks, including plotting.

 [![preview notebook](https://img.shields.io/static/v1?label=render%20on&logo=github&color=87ce3e&message=GitHub)](https://github.com/open-atmos/pint-lite/blob/main/example.ipynb)
 [![launch on mybinder.org](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/open-atmos/pint-lite.git/main?urlpath=lab/tree/example.ipynb)
 [![launch on Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/open-atmos/pint-lite/blob/main/example.ipynb)


## Custom configuration
You can provide custom unit and prefix dictionaries to control which units 
  are included in the lite registry.

```python
custom_prefixes = {
    "short": ("m", "k", ""),
    "long": ("milli", "kilo", ""),
}

custom_units = {
    "short": ("m", "s"),
    "long": ("meter", "second"),
}

ur = distill(
    pint.UnitRegistry(),
    prefixes=custom_prefixes,
    units=custom_units,
)
```
This creates a registry containing only the specified combinations.

Note: Unit names and prefixes must be valid attributes in the supplied Pint registry. 
Long unit names also generate plural forms.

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
