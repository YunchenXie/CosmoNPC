"""Finite-shell response (FSR) for the 000, 202 and 220 shot-noise terms.

Responses A(s)/s and B(s)/s are evaluated at actual Fourier radii. Their finite
continuous limits retain the source zero mode. External shells are continuous;
this approximation does not reproduce Cartesian-shell angular anisotropy.
"""
from collections import OrderedDict
from functools import lru_cache
import logging
import operator

import numpy as np
from mpi4py import MPI

from .s3_fsr_cache import DiskRows, cache_options, geometry_id


FSR_MULTIPOLES = ((0, 0, 0), (2, 0, 2), (2, 2, 0))
_SQRT5 = np.sqrt(5.)


def _angular_config(angu_config):
    if isinstance(angu_config, str) and len(angu_config) == 3 and angu_config.isdecimal():
        angu_config = tuple(map(int, angu_config))
    try:
        ell = tuple(operator.index(value) for value in angu_config)
    except (TypeError, ValueError):
        raise ValueError('angu_config must be 000, 202 or 220') from None
    if ell not in FSR_MULTIPOLES:
        raise ValueError('angu_config must be 000, 202 or 220')
    return ell


def validate_order(order):
    try:
        order = operator.index(order)
    except TypeError:
        raise ValueError('Quadrature order must be an integer of at least 4') from None
    if order < 4:
        raise ValueError('Quadrature order must be an integer of at least 4')
    return order


@lru_cache(None)
def gauss(order):
    return np.polynomial.legendre.leggauss(validate_order(order))


def response_over_radius(a, b, radius, angu_config, order=32, chunk_size=256):
    """Return finite-shell A(s)/s and B(s)/s for each nonnegative radius.

    Integrate p dp q dq over |p-q| <= s <= p+q. For 000 the angular
    factor is one. For 202 it is P2((p^2+s^2-q^2)/(2ps))/sqrt(5);
    for 220 it is P2((s^2-p^2-q^2)/(2pq))/sqrt(5).

    The q integral is analytic and the p integral uses Gauss-Legendre
    quadrature split at every change of the triangle bounds. The 220
    integrand uses a 12-node direct q rule when p < 0.01*s to avoid
    cancellation. Work in scaled units to keep small physical radii stable.
    """
    ell = _angular_config(angu_config)
    z, w = gauss(order)
    try:
        chunk_size = operator.index(chunk_size)
    except TypeError:
        raise ValueError('chunk_size must be a positive integer') from None
    if chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer')
    a0, a1 = map(float, a)
    b0, b1 = map(float, b)
    radius = np.asarray(radius, dtype=float)
    if (not np.all(np.isfinite([a0, a1, b0, b1]))
            or not (0 <= a0 < a1 and 0 <= b0 < b1) or radius.ndim != 1):
        raise ValueError('Need finite valid external bins and a radius vector')
    if np.any(~np.isfinite(radius)) or np.any(radius < 0):
        raise ValueError('Need finite nonnegative radii')
    scale = a1+b1
    a0, a1, b0, b1 = np.array([a0, a1, b0, b1])/scale
    s_all = radius/scale
    ja, jb = (a1**3-a0**3)/3, (b1**3-b0**3)/3
    an, bn = np.zeros_like(radius), np.zeros_like(radius)
    zero = s_all == 0
    overlap = max(0., (min(a1, b1)**3-max(a0, b0)**3)/3)
    bn[zero] = overlap/(ja*jb)
    if ell == (0, 0, 0):
        an[zero] = bn[zero]
    elif ell == (2, 2, 0):
        an[zero] = bn[zero]/_SQRT5
    # The uniform cosine integral of P2 for 202 vanishes at s -> 0.
    active = np.flatnonzero((s_all > max(a0-b1, b0-a1, 0.)) & (s_all < 1.))
    if ell == (2, 2, 0):
        zq, wq = gauss(12)
    for start in range(0, len(active), chunk_size):
        ids = active[start:start+chunk_size]
        s = s_all[ids]
        bounds = np.stack([np.full_like(s, a0), np.full_like(s, a1), s,
                           s+b0, s-b0, b0-s, s+b1, s-b1, b1-s], axis=1)
        bounds = np.sort(np.clip(bounds, a0, a1), axis=1)
        lo, hi = bounds[:, :-1], bounds[:, 1:]
        p = (lo+hi)[..., None]/2+(hi-lo)[..., None]*z/2
        wp = (hi-lo)[..., None]*w/2
        ss = s[:, None, None]
        qlo = np.maximum(b0, np.abs(p-ss))
        qhi = np.minimum(b1, p+ss)
        valid = (qhi > qlo) & (wp > 0) & (p > 0)
        # Invalid nodes contribute zero; placeholders avoid spurious 0/0.
        pp = np.where(valid, p, 1.)
        ql = np.where(valid, qlo, 1.)
        qh = np.where(valid, qhi, 1.)
        d2 = (qh-ql)*(qh+ql)
        if ell == (0, 0, 0):
            inner = d2/2
        elif ell == (2, 0, 2):
            # q dq = -p*s dmu13. The exact angular primitive avoids
            # subtracting large polynomial terms at degenerate triangles.
            mu_lo = np.clip(((pp-ql)*(pp+ql)+ss*ss)/(2*pp*ss), -1., 1.)
            mu_hi = np.clip(((pp-qh)*(pp+qh)+ss*ss)/(2*pp*ss), -1., 1.)
            mu_lo = np.where(valid & (qlo == np.abs(p-ss)), 1., mu_lo)
            mu_hi = np.where(valid & (qhi == p+ss), -1., mu_hi)
            inner = (pp*ss*(mu_lo-mu_hi)
                     * (mu_lo*mu_lo+mu_lo*mu_hi+mu_hi*mu_hi-1)/(2*_SQRT5))
        else:
            c = ss*ss-pp*pp
            log_ratio = np.log1p((qh-ql)/np.where(ql > 0, ql, 1.))
            log_term = np.where(c == 0, 0., c*c*log_ratio)
            inner = (3/(8*pp*pp)*(log_term-c*d2+d2*(qh*qh+ql*ql)/4)-d2/4)/_SQRT5
            small = valid & (p < .01*ss)
            if np.any(small):
                low, high = ql[small], qh[small]
                qq = (low+high)[:, None]/2+(high-low)[:, None]*zq/2
                weights = (high-low)[:, None]*wq/2
                ps = pp[small, None]
                s2 = np.broadcast_to(ss*ss, p.shape)[small, None]
                mu = (s2-ps*ps-qq*qq)/(2*ps*qq)
                inner[small] = np.sum(weights*qq*(3*mu*mu-1)/(2*_SQRT5), axis=1)
        base = np.where(valid, wp*p, 0.)
        norm = 2*ja*jb*s
        an[ids] = np.sum(base*inner, axis=(1, 2))/norm
        bn[ids] = np.sum(base*d2/2, axis=(1, 2))/norm
    # A and B scale as inverse k^2; division by s adds inverse k.
    return an/scale**3, bn/scale**3


# Process-local LRU. Each entry holds only this rank's ordered bin pairs.
_CACHE_BYTES = 128 * 1024**2
_CACHE_ENTRIES = 8
_RESPONSE_CACHE = OrderedDict()


def clear_fsr_cache():
    """Release this process's FSR response tables without any MPI communication."""
    _RESPONSE_CACHE.clear()


def _response_table(key, shape, rank):
    """Return (table, hit). Reserve space before building a new table."""
    if key in _RESPONSE_CACHE:
        _RESPONSE_CACHE.move_to_end(key)
        if rank == 0:
            logging.info("[FSR] rank 0: memory cache hit")
        return _RESPONSE_CACHE[key], True

    size = shape[0] * shape[1] * np.dtype(np.float64).itemsize
    if size > _CACHE_BYTES:
        if rank == 0:
            logging.info("[FSR] rank 0: table exceeds cache budget, streaming rows")
        return None, False
    while (len(_RESPONSE_CACHE) >= _CACHE_ENTRIES or
           sum(t.nbytes for t in _RESPONSE_CACHE.values()) + size > _CACHE_BYTES):
        _RESPONSE_CACHE.popitem(last=False)
    if rank == 0:
        logging.info("[FSR] rank 0: memory cache miss, building %d bytes", size)
    try:
        return np.empty(shape, dtype=np.float64), False
    except MemoryError:
        logging.warning("[FSR] rank %d: insufficient cache memory, streaming rows", rank)
        return None, False


def _geometry(nmesh, box, edges, mode, angular, order):
    edges = np.asarray(edges, dtype=np.float64)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] < 0 or not np.all(np.diff(edges) > 0)):
        raise ValueError("FSR requires finite, nonnegative, strictly increasing edges")
    order = validate_order(order)
    ell = _angular_config(angular)
    if mode not in ("diagonal", "full"):
        raise ValueError("mode must be diagonal or full")
    if (nmesh.shape != (3,) or np.any(nmesh <= 0) or box.shape != (3,)
            or not np.isfinite(box).all() or box[0] <= 0 or not np.all(box == box[0])
            or 2*edges[-1] >= np.min(np.pi*nmesh/box)):
        raise ValueError("FSR requires a cubic box and 2*k_max < Nyquist")
    kf = 2*np.pi/box[0]
    return edges, mode, ell, order, kf, int(np.ceil((2*edges[-1]/kf)**2))+1


def _radial_basis(counts, kf, kmax):
    radii = kf*np.sqrt(np.arange(len(counts)))
    present = (counts > 0) & (radii <= 2*kmax)
    return radii[present], counts[present], present


def _build_row(i, j, edges, radii, counts, ell, order):
    a, b = response_over_radius(edges[i:i+2], edges[j:j+2], radii, ell, order)
    return a, b @ counts


def _lattice_counts(length):
    """Count signed lattice triples by squared radius below the Nyquist cut."""
    counts = np.zeros(length, dtype=np.int64)
    counts[0] = 1
    for _ in range(3):
        # Zero along this axis contributes once, each nonzero magnitude twice.
        previous = counts.copy()
        for x in range(1, int(np.sqrt(length-1))+1):
            shift = x*x
            counts[shift:] += 2*previous[:-shift]
    return counts


def prewarm_fsr(config):
    """Populate disk rows collectively on MPI.COMM_WORLD without reading catalogs.

    Return global row counts. A local fallback is reported as uncached.
    """
    comm = MPI.COMM_WORLD
    _, directory = cache_options(config.get("fsr_cache", False), config.get("fsr_cache_dir"))
    if directory is None:
        raise ValueError("prewarm_fsr requires fsr_cache=True or 'disk'")
    nmesh = np.asarray([operator.index(n) for n in config["nmesh"]], dtype=np.int64)
    box = np.asarray(config["boxsize"], dtype=float)
    nk = operator.index(config["k_bins"])
    edges = np.linspace(config["k_min"], config["k_max"], nk+1)
    edges, mode, ell, order, kf, length = _geometry(
        nmesh, box, edges, config.get("data_vector_mode", "diagonal"),
        config["angu_config"], config.get("fsr_order", 32))
    radii, counts, _ = _radial_basis(_lattice_counts(length), kf, edges[-1])
    key = geometry_id(nmesh, box, edges, ell, order, radii, counts)
    disk = DiskRows(directory, key, len(radii))
    total = nk if mode == "diagonal" else nk*nk
    valid = True
    for row in range(comm.rank, total, comm.size):
        i, j = (row, row) if mode == "diagonal" else divmod(row, nk)
        a, denom = disk.get(i*nk+j, lambda: _build_row(i, j, edges, radii, counts, ell, order))
        if not (denom > 0 and np.isfinite(denom) and np.isfinite(a).all()):
            valid = False
    if not comm.allreduce(valid, op=MPI.LAND):
        raise ValueError("Invalid FSR response or nonpositive normalization")
    hits = comm.allreduce(disk.hits, op=MPI.SUM)
    writes = comm.allreduce(disk.writes, op=MPI.SUM)
    return {"hits": hits, "writes": writes, "uncached": total - hits - writes}


def calculate_s3_fsr(mesh, values, edges, mode, angular, comm, order=32, *,
                     fsr_cache=False, fsr_cache_dir=None):
    """Contract projected Fourier values before the common BK normalization.

    Each rank owns complete ordered bin pairs. Only the radial sums, counts
    and final SN3 are replicated. Negative frequencies share a squared radius.
    """
    memory, directory = cache_options(fsr_cache, fsr_cache_dir)
    nmesh = np.asarray(mesh.pm.Nmesh, dtype=np.int64)
    box = np.asarray(mesh.pm.BoxSize, dtype=float)
    edges, mode, ell, order, kf, length = _geometry(
        nmesh, box, edges, mode, angular, order)
    # A bad local shape must fail on every rank, including those with no rows.
    values = np.asarray(values)
    sizes = comm.allgather(mesh.size if values.shape == mesh.shape else None)
    if None in sizes:
        raise ValueError("FSR values must match the local mesh shape on every rank")
    if sum(sizes) != int(np.prod(nmesh)):
        raise ValueError("FSR requires a full complex mesh")
    squared = sum(np.minimum(ii, nn-ii).astype(np.int64)**2
                  for ii, nn in zip(mesh.i, nmesh)).ravel()
    selected = squared < length
    index = squared[selected]
    del squared
    counts = np.bincount(index, minlength=length).astype(np.int64)
    comm.Allreduce(MPI.IN_PLACE, counts, op=MPI.SUM)
    # Empty pencils yield integer bincounts even with floating weights.
    weights = values.real.ravel()[selected]
    sums = np.bincount(index, weights=weights, minlength=length).astype(np.float64, copy=False)
    comm.Allreduce(MPI.IN_PLACE, [sums, MPI.DOUBLE], op=MPI.SUM)
    del index, selected, weights
    radii, counts, present = _radial_basis(counts, kf, edges[-1])
    sums = sums[present]
    nk = len(edges)-1
    shape = (nk,) if mode == "diagonal" else (nk, nk)
    result = np.zeros(shape, dtype=np.float64)
    rows = range(comm.rank, result.size, comm.size)
    # Look up geometry only after the common reductions. A local miss never
    # changes the order of collectives, even if ranks evict different entries.
    table, hit, disk = None, False, None
    if rows and (memory or directory is not None):
        geometry = geometry_id(nmesh, box, edges, ell, order, radii, counts)
        if memory:
            # A new disk destination must be populated even after a memory-only run.
            key = (geometry, mode, comm.rank, comm.size, directory)
            table, hit = _response_table(key, (len(rows), len(radii)+1), comm.rank)
        if directory is not None and not hit:
            disk = DiskRows(directory, geometry, len(radii))

    def build(i, j):
        return _build_row(i, j, edges, radii, counts, ell, order)

    for local, row in enumerate(rows):
        if hit:
            a, denominator = table[local, :-1], table[local, -1]
        else:
            i, j = (row, row) if mode == "diagonal" else divmod(row, nk)
            if disk is None:
                a, denominator = build(i, j)
            else:
                a, denominator = disk.get(i*nk+j, lambda: build(i, j))
            if table is not None:
                # Keep the division after the dot product, as in the uncached path.
                table[local, :-1] = a
                table[local, -1] = denominator
        result.flat[row] = (a @ sums)/denominator if denominator > 0 else np.nan
    if disk is not None and comm.rank == 0:
        logging.info("[FSR] rank 0: disk rows read=%d written=%d", disk.hits, disk.writes)
    comm.Allreduce(MPI.IN_PLACE, result, op=MPI.SUM)
    if not np.isfinite(result).all():
        raise ValueError("Invalid FSR contraction or nonpositive normalization")
    if table is not None and not hit:
        table.flags.writeable = False
        _RESPONSE_CACHE[key] = table
    return result.astype(np.complex128)
