# pint-lite
Simplified interface to [Pint](https://pint.readthedocs.io/en/stable/) physical units package 
  aimed at interoperability with SciPy and Numba

The goal of the project is to provide unit-aware and unit-naive modes of execution 
  for code that uses SciPy and/or Numba.
As a result, the same unit-friendly codebase can be used for unit-aware plotting and testing,
  while unit-naive execution can be used for number crunching.

Usage of units helps in:
- readability
- testing
- prefix handling
- conversions
- ...


## Development

Clone repository and install dependencies in the editable mode

```bash
git clone git@github.com:open-atmos/pint-lite.git
cd pint-lite
pip install -e .
```

For local testing and CI purposes, additional dependencies are available. 
Install them using flags `dev` and/or `CI_version_pins`:

```bash
pip install -e .[dev,CI_version_pins]
```

For testing:
```bash
pytest
```