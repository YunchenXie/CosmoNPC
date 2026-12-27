# CosmoNPC development roadmap

## High priority · Optional MPI communicators for mock measurements

**Deferred.** The public entry point currently uses `MPI.COMM_WORLD`. The interface below is a proposal. Revisit it before the next large mock campaign, in a change separate from estimator and normalization work.

### Motivation

A job with 128 MPI ranks could run four independent groups of 32 ranks. Each group would measure one mock at a time and move to the next mock as soon as it finishes. This may improve throughput once adding ranks to a single FFT brings little benefit. Concurrent meshes also increase node memory use and simultaneous catalog reads can saturate storage. Choose group sizes from measurements on the target system.

### Proposed scope

- Keep `run_stats(config)` unchanged. Add a keyword-only `comm=None` to `run_stats` and `run_task` in [task_executor.py](../src/cosmonpc/task_executor.py). Use `MPI.COMM_WORLD` only when the caller supplies no communicator.
- Let the caller split and free communicators, assign mocks and choose unique output paths. All ranks in a group must participate in the same measurement. Keep the communicator out of saved configuration and result metadata.
- Preserve estimator formulas, normalization, file formats, cache defaults and return behavior. Leave automatic scheduling and in-memory result APIs for separate proposals.

### Risks to check before implementation

1. Trace catalog reads, mesh creation, FFTs, reductions, barriers and error handling through dependencies. A single collective on the world communicator can hang groups running different workloads or silently mix their results.
2. Each group has its own rank zero. Check directory creation and result filenames for collisions. Separate communicators do not isolate job failures.
3. Share only compatible FSR geometry across groups. Check that changing mock data changes the contraction even on a cache hit. See [FSR technical note](fsr.md).

### Acceptance checklist for future work

- [ ] Compare the unchanged default call and an explicit world communicator against the existing [validation baseline](../tests/validation/README.md). Keep the baseline and tolerances fixed.
- [ ] With four ranks, run two groups of two on distinct small catalogs. Compare each with its own standalone two-rank measurement, including normalization, mode counts, spectra and individual shot-noise terms.
- [ ] Give one group an extra mock while the other finishes early. Use an external timeout to catch unintended world collectives. Confirm that every mock has one intact output.
- [ ] Repeat the grouped comparison with caches off, then with a shared cold and warm FSR disk cache and per-process memory reuse. Check for cross-mock contamination.
- [ ] Provide a small caller-side example. Before recommending a production layout, compare mocks per hour and peak node memory at fixed total resources.
