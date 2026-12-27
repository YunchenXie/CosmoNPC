"""Pointwise Sugiyama/Rayleigh S3 for all allowed Sugiyama multipoles.

Every mesh cell uses its own minimum-image separation in the spherical Bessel
functions. Chunking bounds memory without grouping equal radii. No Bessel
values are cached across measurements. For L > 0, transform the individual T_LM
fields before projecting them along the pair separation.
"""

import numpy as np
from mpi4py import MPI
from scipy.special import spherical_jn
from sympy.physics.wigner import wigner_3j

from .math_evaluator import get_Ylm
from .param_helper import validate_sugi_angular


def _rayleigh_factor(ell1, ell2, L):
    """Angular normalization before division by the catalog normalization I."""
    # Coupling the two Racah harmonics at the same separation gives H*y_LM.
    # The estimator contributes N*H and the plane waves i**(ell1+ell2).
    # Square the exact 3j before conversion to preserve integer low-order factors.
    h = wigner_3j(ell1, ell2, L, 0, 0, 0)
    n = (2*ell1+1)*(2*ell2+1)*(2*L+1)
    return (-1)**((ell1+ell2)//2) * float(n*h**2)


def contract_sugiyama_pointwise(sources_x, k_values, mode, comm,
                                angu_config, *, fixed_los=False, chunk_size=65536):
    """Contract pointwise j_ell1(k1*r) j_ell2(k2*r) with the S3 source."""
    validate_sugi_angular(angu_config)
    ell1, ell2, L = map(int, angu_config)
    factor = _rayleigh_factor(ell1, ell2, L)
    if mode not in ('diagonal', 'full'):
        raise ValueError('mode must be diagonal or full')
    k_values = np.asarray(k_values, dtype=float)
    if k_values.ndim != 1 or np.any(~np.isfinite(k_values)) or np.any(k_values <= 0):
        raise ValueError('Representative k must be a finite positive vector')
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    # Box geometry has only M=0 along the fixed z axis.
    nm = 1 if fixed_los else L+1
    if len(sources_x) != nm:
        raise ValueError('Unexpected number of unprojected real-space sources')
    source_x = sources_x[0]
    nmesh = np.asarray(source_x.pm.Nmesh, dtype=int)
    spacing = np.asarray(source_x.pm.BoxSize, dtype=float)/nmesh
    displacement = [np.where(ii < (nn+1)//2, ii, ii-nn)*dx
                    for ii, nn, dx in zip(source_x.i, nmesh, spacing)]
    radius = np.sqrt(sum(xx*xx for xx in displacement)).ravel()
    if L:
        # Project the L+1 independent components in chunks. Negative M
        # contributes the conjugate of the positive-M product.
        source_shape = source_x.shape
        coordinate_views = [np.broadcast_to(xx, source_shape) for xx in displacement]
        source_values = [np.asarray(field[:]).ravel() for field in sources_x]
        harmonics = [get_Ylm(L, m, Racah_normalized=True) for m in range(nm)]
    else:
        source = np.asarray(source_x[:]).ravel()
    del displacement
    shape = (len(k_values),) if mode == 'diagonal' else (len(k_values),)*2
    local = np.zeros(shape, dtype=complex)
    for start in range(0, radius.size, chunk_size):
        stop = min(start+chunk_size, radius.size)
        chunk_radius = radius[start:stop]
        if L:
            indices = np.unravel_index(np.arange(start, stop), source_shape)
            rhat = [np.divide(xx[indices], chunk_radius, out=np.zeros_like(chunk_radius),
                              where=chunk_radius > 0) for xx in coordinate_views]
            chunk_source = np.zeros(stop-start, dtype=complex)
            for m in range(nm):
                term = source_values[m][start:stop]*harmonics[m](*rhat)
                chunk_source += term if m == 0 else 2*np.real(term)
            del rhat, term, indices
        else:
            chunk_source = source[start:stop]
        argument = k_values[:, None]*chunk_radius[None, :]
        first = spherical_jn(ell1, argument)
        second = first if ell1 == ell2 else spherical_jn(ell2, argument)
        if mode == 'diagonal':
            first *= second
            local += first @ chunk_source
        else:
            local += (first*chunk_source[None, :]) @ second.T
    result = np.empty_like(local)
    comm.Allreduce(local, result, op=MPI.SUM)
    return result * (factor / int(np.prod(nmesh)))
