"""Small mesh checks, runnable with python or mpirun -n 2."""
from math import factorial
import unittest
import warnings

import numpy as np
from mpi4py import MPI
from pmesh.pm import ParticleMesh
from scipy.special import eval_legendre, lpmv, spherical_jn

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
