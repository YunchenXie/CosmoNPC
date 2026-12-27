# CosmoNPC numerical regression

Agents run validation only when explicitly requested by the user, and only within the requested scope. Code changes never require an automatic run.

Run from the repository root in the environment used to build pmesh. The runner imports the local checkout and limits numerical libraries to one thread per rank. Use one host with a shared temporary directory. Only rank zero prepares the inputs.

```bash
conda activate pm_env
mpirun -n 4 python tests/validation/run_validation.py
mpirun -n 4 python tests/validation/run_validation.py --b112
```

The first command runs the SN3 unit tests in `tests/test_s3.py`, then 18 end-to-end measurements and the B112 identities. The unit tests check the FSR weights, mode fallback, and fixed and varying lines of sight against independent angular results. Each regression case compares SN3 with the same estimator in the reference. Different estimators need not agree bin by bin. The second runs only B04, B12, B13 and B14. A nonzero exit signals a failure. Inspect the printed directory under `$PWD/results/validation/` for per-case NumPy outputs, unit-test logs and `report.json`. The original application writes pickled dictionaries. Only load those from a trusted run. The reference NPZ files require no pickle.

## Inputs and coverage

Supply `--data DIR` if the original three files are outside `~/Downloads/BOSS_fits`. The manifest fixes the byte hashes. Each run converts the full Molino pos and vel arrays into six scalar HDF5 columns for RSD along the z axis at $z=0$. Survey auto reads the original LOWZ South galaxy and random0 FITS with BOSS weights, FKP and $0.15<z<0.43$. For cross measurements the temporary A and B catalogs partition each file by zero-based row number $i$. A uses $i\bmod 5<3$ and B takes the remaining rows. No random rows are discarded in the split. This artificial division tests different tracer paths without assuming physical differences between the samples.

Both geometries use TSC, $64^3$ cells and four equal bins. Box uses $L=1000\,h^{-1}\mathrm{Mpc}$ and $0.01\le k\le0.09$ in $h\,\mathrm{Mpc}^{-1}$. P01 starts at zero. Survey uses $L=1800\,h^{-1}\mathrm{Mpc}$ and $0.01\le k\le0.05$ in the same units.

| IDs | Geometry | Tracer | Measurement | Mode and shot noise |
|---|---|---|---|---|
| P01, P02 | Box | AA, AB | $P_0,P_2,P_4$ | interlaced auto, non-interlaced cross |
| P03, P04 | Survey | AA, AB | $P_0,P_2,P_4$ | particle auto, mixed-mesh cross via pk mesh branch |
| B01, B02 | Box | AAA | $B_{000}, B_{202}$ | full fft, full ana |
| B03, B04 | Box | AAA | $B_{220}, B_{112}$ | diagonal fsr, diagonal fft |
| B05, B06 | Box | AAB, ABB | $B_{202}$ | full sugi, diagonal fft |
| B07, B08 | Survey | AAA | $B_{000}, B_{202}$ | full ana, diagonal fft |
| B09 | Survey | AAA | $B_{220}$ | diagonal sugi |
| B10, B11 | Survey | AAB, ABB | $B_{202}$ | full fsr, diagonal ana, both mixed-mesh |
| B12 | Survey | AAA | $B_{112}$ | diagonal fft |
| B13, B14 | Box | AAA | $B_{112}$ | full fft, all bins vs blocks of two |

## How to interpret a failure

The suite checks the grid, counts, finite values, raw and final spectra, available normalization and catalog metadata, shot noise and all four bispectrum shot terms. It also recomputes the sum of the shot terms and the final subtraction. The Box $B_{112}$ checks compare full and diagonal outputs, exchange the first two identical legs, and compare block sizes. Both geometries must produce nonzero raw signal and SN3. A reference freezes observed behavior. Independent physics comparisons remain necessary before accepting a change to the estimator.

For each array with reference $y$, the allowed absolute difference at index $i$ is

$$
r|y_i|+a\max_j|y_j|.
$$

The pair $(r,a)$ is $(10^{-9},10^{-11})$ for power multipoles, $(10^{-8},10^{-10})$ for bispectra and their shot terms, and $(10^{-11},10^{-13})$ for other floating metadata. Counts are exact. Effective wavenumbers use $10^{-12}|y_i|+10^{-14}$. The printed scaled difference is the maximum across arrays of the largest absolute discrepancy divided by the array's peak reference amplitude, with divisor one for all-zero references. Acceptance is elementwise.

Times are wall seconds. Field preparation includes catalog processing and painting. The second interval includes estimator, output and synchronization. Peak MiB is the maximum process high-water mark across ranks since launch, cumulative through that case. Total elapsed time includes imports and temporary catalog preparation, excluding MPI launcher overhead. Timing changes do not fail the numerical test.

## Reference versions and manual approval

The default is the single version named in `reference/CURRENT`. Its manifest hash must match the last entry in `reference/CHANGELOG.md`. Keep those two files and the immutable version folders together under version control. The initial v1 corresponds to the working tree including uncommitted changes. Each manifest records the source hashes.

If available, review the validation report for the changed code. Investigate every failure, including any change outside the intended algorithm. For a justified change, use an unused higher number. These examples assume v1 is current.

```bash
mpirun -n 4 python tests/validation/run_validation.py --record v2
python tests/validation/baseline.py review v2
mpirun -n 4 python tests/validation/run_validation.py --reference v2
```

Recording runs internal consistency tests and creates a candidate without assessing agreement with the prior version. Review prints per-case differences against CURRENT, including field-level mean and maximum absolute relative differences and bin values for changed arrays. Old zeros have undefined relative differences and are assessed in absolute units. Changed case definitions require separate scientific review. The original input files must match. The new version records the exact parent manifest. If another version becomes current first, record a fresh candidate.

Only the owner should run the following command directly in a terminal, after inspecting the differences and independently verifying the new algorithm. Replace the three example arguments with the full candidate validation report path, actual reason and supporting evidence.

```bash
python tests/validation/baseline.py promote v2 \
    --report results/validation/RUN_ID/report.json \
    --reason "Describe the algorithm change" \
    --evidence "Describe independent checks and their results"
```

The command reprints the review and asks for a phrase containing both versions and a prefix of the candidate manifest hash. A pipe, a generic yes, a recording report, a partial run or a report from different source files cannot authorize a switch. Cancel with Ctrl-C. Accepted promotions append the reason, evidence, changed case IDs and hashes to the history and replace CURRENT. Prior versions stay available via `--reference v1`. Keep the full reports for later review. A post-switch run is optional and requires an explicit request.

This is a local workflow guard. Anyone with write access can edit files directly. A terminal prompt cannot establish the operator's identity. If the history and pointer disagree, inspect the last approved change and restore the matching pair from version control before continuing.

Run the isolated approval tests with `python tests/validation/test_baseline.py`. They only use a temporary directory and synthetic data.
