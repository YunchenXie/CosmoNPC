"""Small mesh checks, runnable with python or mpirun -n 2."""
from contextlib import contextmanager
from math import factorial
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import warnings

import numpy as np
from mpi4py import MPI
from pmesh.pm import ParticleMesh
from scipy.special import eval_legendre, lpmv, spherical_jn

from cosmonpc import catalog_processor, s3_fsr, s3_fsr_cache
from cosmonpc.param_helper import resolve_shotnoise_mode, validate_shotnoise_mode
from cosmonpc.s3_fsr import calculate_s3_fsr, response_over_radius
from cosmonpc.s3_sugiyama import contract_sugiyama_pointwise


class TestSN3(unittest.TestCase):
    def setUp(self):
        self.comm = MPI.COMM_WORLD
        self.pm = ParticleMesh(BoxSize=[2*np.pi]*3, Nmesh=[16]*3,
                               dtype="complex128", comm=self.comm)

    def test_modes(self):
        for mode in ("ana", "fft", "fsr", "sugi"):
            validate_shotnoise_mode(mode, [2, 0, 2], "aaa")
        for angular in ((0, 2, 2), (1, 1, 1), (2, 1, 2), (2, 0, 4), (-1, -1, 0)):
            for mode in ("fsr", "sugi"):
                with self.assertRaises(ValueError):
                    resolve_shotnoise_mode(mode, angular, "aab", rank=self.comm.rank)
        with self.assertRaises(ValueError):
            validate_shotnoise_mode("both")

    def test_fsr_fallback(self):
        for tracer in ("aaa", "aab", "aba", "abb", "abc"):
            active = tracer in ("aaa", "aab")
            for angular in ((1, 1, 2), (4, 0, 4), (2, 2, 0), (2, 0, 2), (0, 0, 0)):
                fallback = active and angular in ((1, 1, 2), (4, 0, 4))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    for mode in ("ana", "fft", "sugi", "fsr"):
                        used = resolve_shotnoise_mode(mode, angular, tracer, rank=self.comm.rank)
                        self.assertEqual(used, "ana" if fallback and mode == "fsr" else mode)
                self.assertEqual(len(caught), int(fallback and self.comm.rank == 0))
                if caught:
                    self.assertIn("falling back to 'ana'", str(caught[0].message))

    def test_fsr_angular_weights(self):
        # All pairs in this rectangle satisfy the triangle constraint at s=1.
        # Integrate both radii directly, independently of the inner primitives.
        z, w = np.polynomial.legendre.leggauss(32)
        p = (.375 + .125*z)[:, None]
        q = (1.125 + .125*z)[None, :]
        ja, jb = (.5**3 - .25**3)/3, (1.25**3 - 1)/3
        weight = p*q*.125**2*np.outer(w, w)/(2*ja*jb)
        for angular, kernel in (
            ((0, 0, 0), 1.),
            ((2, 0, 2), eval_legendre(2, (q*q-p*p-1)/(2*p))/np.sqrt(5)),
            ((2, 2, 0), eval_legendre(2, (1-p*p-q*q)/(2*p*q))/np.sqrt(5)),
        ):
            a, b = response_over_radius([.25, .5], [1., 1.25], [1.], angular)
            np.testing.assert_allclose([a[0], b[0]], [(weight*kernel).sum(), weight.sum()],
                                       rtol=1e-12, atol=1e-14)

    def test_fsr_memory_cache(self):
        s3_fsr.clear_fsr_cache()
        self.addCleanup(s3_fsr.clear_fsr_cache)
        mesh = self.pm.create(type="complex")
        edges = np.array([.1, .6, 1.2])
        for mode in ("full", "diagonal"):
            for ell in ((0, 0, 0), (2, 0, 2), (2, 2, 0)):
                def measure(enabled):
                    return calculate_s3_fsr(mesh, mesh[:], edges, mode, ell, self.comm,
                                            fsr_cache=enabled)

                mesh[:] = 1.
                with patch.object(s3_fsr, "response_over_radius", wraps=response_over_radius) as fn:
                    cold = measure("memory")
                    builds = fn.call_count
                    mesh[:] = 3.25
                    warm = measure("memory")
                    warm_calls = fn.call_count
                    direct = measure(False)
                    calls = fn.call_count
                    # Independent eviction on rank zero must not alter collectives.
                    if self.comm.rank == 0:
                        s3_fsr.clear_fsr_cache()
                    mixed = measure("memory")
                expected = len(range(self.comm.rank, cold.size, self.comm.size))
                self.assertEqual((builds, warm_calls, calls), (expected, expected, 2*expected))
                np.testing.assert_allclose(warm, 3.25*cold, atol=1e-14)
                np.testing.assert_allclose(warm, direct, rtol=1e-13, atol=1e-14)
                np.testing.assert_allclose(mixed, direct, rtol=1e-13, atol=1e-14)

    def test_fsr_cache_geometry_and_budget(self):
        s3_fsr.clear_fsr_cache()
        self.addCleanup(s3_fsr.clear_fsr_cache)
        mesh = self.pm.create(type="complex")
        mesh[:] = 1.
        edges = np.array([.1, .6, 1.2])
        def measure(order):
            return calculate_s3_fsr(mesh, mesh[:], edges, "full", (0, 0, 0),
                                    self.comm, order=order, fsr_cache="memory")

        with patch.object(s3_fsr, "response_over_radius", wraps=response_over_radius) as fn:
            measure(32)
            edges[1] = .7
            measure(32)
            measure(16)
            measure(16)
            s3_fsr.clear_fsr_cache()
            with patch.object(s3_fsr, "_CACHE_BYTES", 1):
                small = measure(32)
                measure(32)
        self.assertEqual(fn.call_count, 5*len(range(self.comm.rank, 4, self.comm.size)))
        self.assertFalse(s3_fsr._RESPONSE_CACHE)
        np.testing.assert_allclose(small, 1.)

    @contextmanager
    def shared_directory(self):
        # Run on one node or set TMPDIR to a shared filesystem.
        tmp = TemporaryDirectory() if self.comm.rank == 0 else None
        path = self.comm.bcast(tmp.name if tmp else None, root=0)
        try:
            yield Path(path)
        finally:
            self.comm.Barrier()
            if tmp:
                tmp.cleanup()

    def test_fsr_collective_inputs(self):
        mesh = self.pm.create(type="complex")
        for edges, order in (([0., 1.], 3), ([0., 0.], 32), ([np.nan, 1.], 32),
                             ([-1., 1.], 32), ([0.], 32)):
            with self.assertRaises(ValueError):
                calculate_s3_fsr(mesh, mesh[:], edges, "diagonal", "000", self.comm, order)
        values = mesh[:] if self.comm.rank else np.empty(0)
        with self.assertRaisesRegex(ValueError, "local mesh shape"):
            calculate_s3_fsr(mesh, values, [0., 1.], "diagonal", "000", self.comm)

    def test_fsr_timeout_keeps_other_rows(self):
        with TemporaryDirectory() as tmp:
            disk = s3_fsr_cache.DiskRows(Path(tmp), "geometry", 1)
            def build():
                return np.ones(1), 1.
            disk.get(1, build)
            with patch.object(s3_fsr_cache, "_lock", side_effect=TimeoutError):
                disk.get(0, build)
            disk.get(1, lambda: self.fail("lost warm row after timeout"))
            self.assertEqual(disk.hits, 1)
            disk.get(2, build)
            self.assertEqual(disk.writes, 2)

    def test_fsr_prewarm(self):
        mesh = self.pm.create(type="complex")
        mesh[:] = 1.
        with self.shared_directory() as directory:
            cfg = dict(nmesh=[16]*3, boxsize=[2*np.pi]*3, k_min=.1, k_max=1.2,
                       k_bins=2, angu_config=[2, 0, 2], data_vector_mode="full",
                       fsr_cache="disk", fsr_cache_dir=directory, fsr_order=16)
            cold = s3_fsr.prewarm_fsr(cfg)
            cfg["data_vector_mode"] = "diagonal"
            warm = s3_fsr.prewarm_fsr(cfg)
            args = (mesh, mesh[:], np.linspace(.1, 1.2, 3), "diagonal", "202", self.comm)
            ref = calculate_s3_fsr(*args, order=16)
            with patch.object(s3_fsr, "response_over_radius", wraps=response_over_radius) as fn:
                observed = calculate_s3_fsr(*args, order=16, fsr_cache="disk",
                                            fsr_cache_dir=directory)
            self.assertEqual(cold["writes"], 4)
            self.assertEqual(warm["hits"], 2)
            self.assertEqual(fn.call_count, 0)
            np.testing.assert_allclose(observed, ref, rtol=1e-13, atol=1e-14)

    def test_fits_partition(self):
        import fitsio
        with self.shared_directory() as directory:
            files = [str(directory / name) for name in ("a.fits", "b.fits")]
            if self.comm.rank == 0:
                for path, ids in zip(files, (range(7), range(7, 18))):
                    rows = np.zeros(len(ids), dtype=[("ROWID", "i8")])
                    rows["ROWID"] = list(ids)
                    fitsio.write(path, rows)
            self.comm.Barrier()
            data, odd = catalog_processor.fits_reader(
                self.comm, files, ["ROWID"], return_odd=True)
            np.testing.assert_array_equal(odd, data["ROWID"] % 2 == 1)

    def test_fsr_disk_cache(self):
        s3_fsr.clear_fsr_cache()
        self.addCleanup(s3_fsr.clear_fsr_cache)
        mesh = self.pm.create(type="complex")
        mesh[:] = 1.5
        edges = np.array([.1, .6, 1.2])
        with self.shared_directory() as tmp:
            directory = tmp / "cache"

            def measure(mode="full", **options):
                return calculate_s3_fsr(mesh, mesh[:], edges, mode, (2, 0, 2),
                                        self.comm, fsr_cache_dir=directory, **options)

            ref = measure()
            no_disk = not directory.exists()
            cold = measure(fsr_cache=True)
            s3_fsr.clear_fsr_cache()
            mesh[:] = 3.
            with patch.object(s3_fsr, "response_over_radius", wraps=response_over_radius) as fn:
                warm = measure(fsr_cache="disk")
                hits = fn.call_count
                files = list(directory.glob("*/*.bin"))
                self.comm.Barrier()
                if self.comm.rank == 0:
                    for path in files:
                        path.write_bytes(b"truncated")
                self.comm.Barrier()
                repaired = measure(fsr_cache="disk")
            self.assertTrue(no_disk)
            self.assertEqual(hits, 0)
            self.assertEqual(len(files), 4)
            self.assertEqual(fn.call_count, len(range(self.comm.rank, 4, self.comm.size)))
            for observed in (cold, warm/2, repaired/2):
                np.testing.assert_allclose(observed, ref, rtol=1e-13, atol=1e-14)

    def test_fsr_constant_monopole(self):
        mesh = self.pm.create(type="complex")
        mesh[:] = 3.25
        edges = np.array([0.1, 0.6, 1.2])
        for mode in ("diagonal", "full"):
            sn = calculate_s3_fsr(mesh, mesh[:], edges, mode, (0, 0, 0), self.comm)
            np.testing.assert_allclose(sn, 3.25)

    def test_fsr_zero_radius(self):
        for angular, ratio in [((0, 0, 0), 1), ((2, 0, 2), 0), ((2, 2, 0), 1/np.sqrt(5))]:
            a, b = response_over_radius([1, 2], [1, 2], [0.], angular)
            np.testing.assert_allclose(b, 3/7)
            np.testing.assert_allclose(a, ratio*b)

    def test_bessel_axis_impulse(self):
        # A unit source one cell from the origin along -z has y_L0=1 for even L.
        source = self.pm.create(type="real")
        x, y, z = source.i
        source[:] = (x == 0) & (y == 0) & (z == 15)
        k = np.array([1.2, 2.7])
        kr = k*2*np.pi/16
        for angular, factor in [
            ((0, 0, 0), 1), ((2, 0, 2), -5), ((2, 2, 0), 5),
            ((1, 1, 0), -3), ((1, 1, 2), -6), ((2, 2, 2), 50/7),
            ((3, 1, 2), 9), ((4, 0, 4), 9), ((4, 4, 0), 9),
        ]:
            expected = factor/16**3 * np.outer(
                spherical_jn(angular[0], kr), spherical_jn(angular[1], kr)
            )
            for mode in ("full", "diagonal"):
                result = contract_sugiyama_pointwise(
                    [source], k, mode, self.comm, angular, fixed_los=True, chunk_size=73
                )
                np.testing.assert_allclose(result, expected if mode == "full" else expected.diagonal())

    def test_survey_projection(self):
        # LOS (0,2,-1) and separation (1,1,1) give cos(gamma)=1/sqrt(15).
        # The addition theorem checks the complex M sum against one Legendre value.
        k = np.array([1.2, 2.7])
        kr = k*np.sqrt(3)*2*np.pi/16
        for angular, factor in [((1, 1, 2), -6), ((3, 1, 2), 9), ((4, 0, 4), 9)]:
            ell1, ell2, L = angular
            sources = []
            for m in range(L+1):
                field = self.pm.create(type="real")
                x, y, z = field.i
                ylm_conj = (np.sqrt(factorial(L-m)/factorial(L+m))
                            * lpmv(m, L, -1/np.sqrt(5)) * (-1j)**m)
                field[:] = ylm_conj * ((x == 1) & (y == 1) & (z == 1))
                sources.append(field)
            expected = (factor * eval_legendre(L, 1/np.sqrt(15)) / 16**3
                        * np.outer(spherical_jn(ell1, kr), spherical_jn(ell2, kr)))
            for mode in ("full", "diagonal"):
                result = contract_sugiyama_pointwise(
                    sources, k, mode, self.comm, angular, chunk_size=73
                )
                np.testing.assert_allclose(result, expected if mode == "full" else expected.diagonal(),
                                           rtol=1e-12, atol=1e-18)


if __name__ == "__main__":
    unittest.main()
