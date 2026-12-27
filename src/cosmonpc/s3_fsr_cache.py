"""Optional, rank-independent FSR geometry cache. No MPI calls or catalog data."""
from contextlib import contextmanager
import errno
import hashlib
import logging
import os
from pathlib import Path
import tempfile
import time

import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None


# Bump when the angular response, normalization or serialization changes.
_VERSION = b'cosmonpc-fsr-v1-f64'
_WAIT_SECONDS = 30.


def cache_options(setting, directory):
    if isinstance(setting, (bool, np.bool_)):
        memory = disk = bool(setting)
    elif isinstance(setting, str) and setting in ('memory', 'disk'):
        memory, disk = setting == 'memory', setting == 'disk'
    else:
        raise ValueError("fsr_cache must be False, True, 'memory' or 'disk'")
    if not disk:
        return memory, None
    if directory is None:
        directory = '.cosmonpc_cache/fsr'
    if not isinstance(directory, (str, os.PathLike)) or not os.fspath(directory):
        raise ValueError("fsr_cache_dir must be a nonempty directory path or None")
    return memory, Path(directory).absolute()


def geometry_id(nmesh, box, edges, ell, order, radii, counts):
    """Bind the row to its exact global radial basis, independently of layout."""
    h = hashlib.sha256(_VERSION)
    for x, dtype in ((nmesh, '<i8'), (box, '<f8'), (edges, '<f8'), (ell, '<i8'),
                     ([order], '<i8'), (radii, '<f8'), (counts, '<i8')):
        data = np.asarray(x, dtype=dtype).tobytes()
        h.update(len(data).to_bytes(8, 'little'))
        h.update(data)
    return h.hexdigest()


@contextmanager
def _lock(path, row):
    # POSIX byte-range locks are released on process exit. Keep the lock inode
    # stable. Atomic replacement also protects readers on lockless filesystems.
    if fcntl is None:
        yield
        return
    with path.open('a+b') as stream:
        deadline = time.monotonic() + _WAIT_SECONDS
        while True:
            try:
                fcntl.lockf(stream, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, row)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('FSR cache lock timeout')
                time.sleep(.05)
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.ENOLCK,
                                     getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)):
                    raise
                # Concurrent builders may duplicate work. Each publishes a
                # complete checked row by atomic replacement in the same directory.
                break
        yield


def _read(path, tag, n):
    # Fixed-length binary rows, no pickle. A digest covers both the key and data.
    size = (n+1)*8
    try:
        with path.open('rb') as f:
            digest, data = f.read(32), f.read(size+1)
    except FileNotFoundError:
        return None
    if len(data) != size or hashlib.sha256(tag+data).digest() != digest:
        return None
    row = np.frombuffer(data, dtype='<f8')
    if row[-1] > 0 and np.isfinite(row).all():
        return row[:-1], row[-1]
    return None


def _publish(path, tag, a, denominator):
    data = np.asarray(a, dtype='<f8').tobytes() + np.asarray(denominator, dtype='<f8').tobytes()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(hashlib.sha256(tag+data).digest())
            f.write(data)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class DiskRows:
    """Read and atomically publish one ordered pair at a time, across jobs."""

    def __init__(self, root, key, n):
        self.folder = root / key
        self.n = n
        self.hits = self.writes = 0
        self.writable = True

    def get(self, row, build):
        path = self.folder / f'{row}.bin'
        tag = f'{self.folder.name}/{row}'.encode()

        def read():
            result = _read(path, tag, self.n)
            if result is not None:
                self.hits += 1
            return result

        try:
            result = read()
        except OSError as exc:
            logging.warning("[FSR] cannot read row %d (%s)", row, exc)
            return build()
        if result is not None:
            return result
        if not self.writable:
            return build()

        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with _lock(self.folder / '.lock', row):
                result = read()
                if result is not None:
                    return result
                result = build()
                a, denom = result
                if denom > 0 and np.isfinite(denom) and np.isfinite(a).all():
                    _publish(path, tag, a, denom)
                    self.writes += 1
                return result
        except TimeoutError:
            # Another job may have published while we waited. Keep later rows enabled.
            if result is None:
                try:
                    result = read()
                except OSError:
                    pass
            if result is None:
                logging.warning("[FSR] row %d timed out, computing locally", row)
        except OSError as exc:
            if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM, errno.ENOSPC, errno.EDQUOT):
                self.writable = False
            logging.warning("[FSR] cannot cache row %d (%s)", row, exc)
        return result if result is not None else build()
