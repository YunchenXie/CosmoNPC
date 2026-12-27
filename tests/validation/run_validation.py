"""MPI numerical regression and timing suite. Run with the checkout's src/."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

START = time.perf_counter()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent)]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

from mpi4py import MPI
import numpy as np
from cosmonpc import run_stats
from cases import cases, digest, prepare, BOX, DATA, RAND
import baseline as versions
from compare import check_output, compare, extract
from test_b112 import B112, check_b112

comm = MPI.COMM_WORLD
leader = comm.rank == 0


class StageTimer(logging.Handler):
    """Use the existing rank-zero boundary after mesh construction."""
    boundary = None

    def emit(self, record):
        if record.module == "task_executor" and record.getMessage().startswith("Time to create"):
            self.boundary = time.perf_counter()


def provenance():
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True)
    files = sorted((ROOT / "src/cosmonpc").rglob("*.py"))
    return dict(commit=rev.stdout.strip(), source={str(p.relative_to(ROOT)): digest(p) for p in files},
                timestamp=datetime.now(timezone.utc).isoformat(), ranks=comm.size,
                python=sys.version, mpi=MPI.Get_library_version(),
                packages={k: version(k) for k in ("numpy", "scipy", "sympy", "mpi4py",
                                                 "pmesh", "fitsio", "h5py")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads/BOSS_fits")
    parser.add_argument("--reference", type=Path, help="version or directory (default CURRENT)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record", type=Path, help="record a candidate e.g. v2, without changing CURRENT")
    group.add_argument("--b112", action="store_true", help="only the four B112 runs")
    args = parser.parse_args()
    if args.record and args.reference:
        parser.error("--record and --reference cannot be combined")
    root = args.data.resolve()
    output = Path.cwd() / "results/validation"
    if leader:
        output = output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        print("Output root", output, flush=True)
        active = versions.current()
        if args.record:
            args.record = versions.record_target(args.record)
            print("Candidate", args.record, flush=True)
        if args.reference is None:
            args.reference = active
        elif args.reference == Path(args.reference.name):
            args.reference = versions.version_path(args.reference.name)
        args.reference = args.reference.resolve()
        ref = versions.read_manifest(args.reference)
        stamp = digest(args.reference / "manifest.json")
        print("Reference", args.reference, flush=True)
        output.mkdir(parents=True)
        scratch = tempfile.TemporaryDirectory(prefix="cosmonpc-")
        work = Path(scratch.name)
        manifest = provenance()
        manifest["inputs"] = {name: digest(root / name) for name in (BOX, DATA, RAND)}
        manifest["cases"] = cases(Path("input"), Path("prepared"))
        if manifest["inputs"] != ref["inputs"]:
            raise ValueError("Baseline inputs mismatch")
        if args.record:
            manifest["parent"] = dict(version=active.name, sha256=stamp)
        elif manifest["cases"] != ref["cases"]:
            raise ValueError("Baseline cases mismatch")
        prepare(root, work, split=not args.b112)
    output, work = comm.bcast((output, work) if leader else None)
    if not args.b112:
        suite = unittest.defaultTestLoader.loadTestsFromName("test_s3")
        with (output / f"s3-rank{comm.rank}.log").open("w") as stream:
            status = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        if not comm.allreduce(status.wasSuccessful() and status.testsRun > 0, op=MPI.LAND):
            raise RuntimeError(f"SN3 unit tests failed, see {output}")
    timer = StageTimer()
    logging.basicConfig(handlers=[timer], level=logging.INFO if leader else logging.WARNING,
                        force=True)
    results, failures, rows = {}, [], {}
    for key, cfg in cases(root, work).items():
        if args.b112 and key not in B112:
            continue
        cfg["output_dir"] = str(output / key)
        timer.boundary = None
        comm.Barrier()
        start = time.perf_counter()
        run_stats(cfg)
        comm.Barrier()
        end = time.perf_counter()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = comm.reduce(rss, op=MPI.MAX)
        if not leader:
            continue
        peak /= 2**20 if sys.platform == "darwin" else 1024
        arrays = results[key] = extract(output / key, cfg)
        errors = check_output(arrays, cfg)
        diff = None
        if not args.record:
            path = args.reference / (key + ".npz")
            if digest(path) != ref["checksums"][key]:
                raise ValueError(f"Damaged reference {key}")
            with np.load(path, allow_pickle=False) as baseline:
                mismatch, diff = compare(arrays, dict(baseline))
            errors.extend(mismatch)
        failures.extend(f"{key} {msg}" for msg in errors)
        rows[key] = dict(seconds=end-start, process_peak_mib=peak, errors=errors,
                         max_scaled_diff=diff,
                         field_seconds=timer.boundary-start if timer.boundary else None,
                         estimator_and_save_seconds=end-timer.boundary if timer.boundary else None)
        metric = "" if diff is None else f"scaled diff {diff:.2e}"
        print(key, "FAIL" if errors else "PASS", f"{end-start:.2f}s", metric, *errors, flush=True)
    if leader:
        identities = check_b112(results, compare)
        failures.extend("B112 " + msg for msg in identities)
        print("B112 identities", "FAIL" if identities else "PASS", *identities)
        scratch.cleanup()
        if args.record and not failures:
            args.record.mkdir(parents=True, exist_ok=False)
            manifest["checksums"] = {}
            for key, arrays in results.items():
                path = args.record / (key + ".npz")
                np.savez(path, **arrays)
                manifest["checksums"][key] = digest(path)
            (args.record / "manifest.json").write_text(json.dumps(manifest, indent=2))
        total = time.perf_counter() - START
        mode = "record" if args.record else "b112" if args.b112 else "validate"
        report = dict(metadata=manifest, reference=str(args.reference), mode=mode,
                      reference_sha256=stamp, candidate=str(args.record) if args.record else None,
                      measurements=rows, failures=failures, elapsed_seconds=total)
        (output / "report.json").write_text(json.dumps(report, indent=2))
        print("FAIL" if failures else "CANDIDATE ONLY" if args.record else "PASS", len(rows), "measurements", f"{total:.2f}s")
    return comm.bcast(int(bool(failures)) if leader else None)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        comm.Abort(1)
