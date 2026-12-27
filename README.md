![CosmoNPC](resources/banner.png)

# <img src="resources/logo.png" alt="" width="40" align="absmiddle"> CosmoNPC

CosmoNPC is a Python/MPI code for mesh-based measurements of large-scale structure statistics in box-like and survey-like geometries.

Current focus:

- power spectrum multipoles: `pk`
- Sugiyama bispectrum multipoles: `bk_sugi`
- auto and cross correlations
- box and survey catalogs
- MPI-distributed FFT-based estimators

## Current Scope

- `pk`
  - box-like
  - survey-like
  - auto / cross
  - user-specified `poles`

- `bk_sugi`
  - box-like
  - survey-like
  - auto (`aaa`) and cross (`aab`, `aba`, `abb`, `abc`)
  - `data_vector_mode` = `diagonal` or `full`
  - `shotnoise_mode` = `ana`, `fsr`, `sugi` or `fft`

`bk_sco` is not part of the stable workflow yet.

## Package Layout

Main modules:

- `task_executor.py`
- `catalog_processor.py`
- `mesh_generator.py`
- `math_evaluator.py`
- `clustering_estimator.py`
- [`s3_fsr.py`](src/cosmonpc/s3_fsr.py)
- [`s3_sugiyama.py`](src/cosmonpc/s3_sugiyama.py)
- `param_helper.py`

Representative configs:

- `src/cosmonpc/config/pk_box.py`
- `src/cosmonpc/config/pk_survey.py`
- `src/cosmonpc/config/bk_sugi_box.py`
- `src/cosmonpc/config/bk_sugi_survey.py`

Example:

- `example.py`

## Install

```bash
pip install git+https://github.com/YunchenXie/CosmoNPC.git
```

Core dependencies are listed in `pyproject.toml`. In practice you need at least:

- `numpy`
- `mpi4py`
- `pmesh`
- `sympy`
- `numexpr`
- `astropy`
- `fitsio`
- `h5py`
- `scipy`

## Minimal Usage

The code is config-driven.

```python
from copy import deepcopy
from cosmonpc import run_stats
from cosmonpc.config import bk_sugi_survey

config = deepcopy(bk_sugi_survey.CONFIG)
config["output_dir"] = "./results"
run_stats(config)
```

Run with MPI, for example:

```bash
mpirun -n 4 python example.py
```

## Key Configuration Fields

- `statistic`: `pk` or `bk_sugi`
- `geometry`: `box-like` or `survey-like`
- `correlation_mode`: `auto` or `cross`
- `tracer_type`: `aaa`, `aab`, `aba`, `abb`, or `abc` (the order identifies the three bispectrum legs)
- `catalogs`: input file paths
- `column_names`: catalog column mapping
- `nmesh`: mesh size `[nx, ny, nz]`
- `boxsize`: box size in `Mpc/h`
- `sampler`: `ngp`, `cic`, `tsc`, or `pcs`
- `interlaced`: whether to use interlaced painting
- `k_min`, `k_max`, `k_bins`: k-bin settings
- `poles`: power-spectrum multipoles
- `angu_config`: bispectrum angular configuration `[ell_1, ell_2, L]`
- `data_vector_mode`: `diagonal` or `full` for `bk_sugi`
- `shotnoise_mode` selects `ana`, `fsr`, `sugi` or `fft` for `bk_sugi`. To compare the methods, run each separately in a different output directory and compare `SN_terms["SN3"]`.
- `normalization_scheme`: normalization mode
- `alpha_scheme`: survey alpha convention
- `high_order_mode`: `default`, `fast`, or `compare` for survey `pk` high-order multipoles
- `output_dir`: output directory

### Choosing the SN3 estimator

Set `shotnoise_mode` for `bk_sugi` in box or survey geometry. All four choices
work with diagonal and full bin pairs.

- `ana` uses the analytical approximation with third-leg bins.
- `fft` directly contracts shell-filtered fields.
- `sugi` uses the pointwise Sugiyama estimator for every allowed multipole
  ($\ell_1\geq\ell_2$, even $L$, even total degree and the triangle rule).
  It evaluates spherical Bessel functions at minimum-image separations using
  the effective wavenumber of each nonempty bin, which must be positive.
  Survey measurements project $M=0,\ldots,L$ and recover negative orders by
  conjugation. Boxes use $M=0$ along the fixed line of sight.
- `fsr` (finite-shell response) integrates over the two external shells for
  $000$, $202$ and $220$ using the actual Fourier radii of the third leg,
  including zero. For other valid multipoles with nonzero SN3 contributions
  (`aaa` or `aab`), rank zero warns and all ranks use `ana`.

Bin order matters for $\ell_1\ne\ell_2$. The saved `shotnoise_mode` records
the request and `shotnoise_mode_used` records the method used for SN3.
For `aba`, `abb` and `abc`, SN3 is zero and `shotnoise_mode_used` is `None`.

For the finite-shell integrals and their numerical limits, see the
[FSR technical note](docs/fsr.md) or [中文版](docs/fsr-zh.md).
The [validation guide](tests/validation/README.md) describes the MPI regression
suite, its input catalogs and how to interpret differences from the reference.

## Input Formats

Box-like catalogs:

- `.npy`, `.fits`, `.h5`, `.hdf5`
- Cartesian positions are expected
- optional velocity columns can be used for RSD

Survey-like catalogs:

- currently `.fits`
- typical fields include `RA`, `DEC`, `Z`, `WEIGHT_FKP`, completeness weights, and `NZ`

Preprocessed catalogs can also be passed directly through `catalogs` as structured NumPy arrays, without writing FITS or HDF5 files. They should contain `Position` and `WEIGHT`; survey catalogs additionally require `WEIGHT_FKP` and `NZ`. In MPI runs, each rank should pass its local rows.

## Output

Results are written to `output_dir` as `.npy` dictionaries.

Typical outputs include:

- final measured statistic
- raw signal term
- shot-noise terms
- normalization metadata
- effective k values and mode counts

## Technical Features

- Symmetry-aware bispectrum loops reduce redundant calculations.
- The box and survey Sugiyama estimators include tracer-dependent shot-noise corrections.
- In `bk_sugi` full mode, `block_size` accelerates the calculation by trading memory for reuse: larger blocks keep more intermediate shell/binned fields in memory, so the code can reuse them across many `(k1, k2)` pairs instead of rebuilding them repeatedly.

## Notes

- `full` bispectrum mode supports block-based evaluation through `block_size`.
- Survey and box pipelines do not share exactly the same normalization and shot-noise structure.
- Small smoke tests can be run with reduced `nmesh`, smaller catalogs, and fewer bins before launching production jobs.
