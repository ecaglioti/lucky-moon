"""Deformation stacking: block matching on a grid of nodes, smooth warp of every frame, adaptive smoothing.

For each frame f_i and reference R (leave-one-out, exact by linearity:  R_i = (N R - f_i) / (N - 1)):
    D1 = match(f_i, R),   D2 = match(f_i(x + u(D1)), R),   D_i = D1 + D2          (nodes every ST px)
after `outer` passes (new reference = new stack):
    d_i = D_i - mean_i D_i                                        (mean geometry: the stack is not distorted)
adaptive smoothing of the field, per node:
    sigma = smax + (smin - smax) min(2q, 1),   q = E / (E + median E),   E = G_10 * |grad G_1 R|^2
(detailed regions follow the local seeing closely, flat regions get a stiffer field: less noise in the warp)
    S = (1/N) sum_i f_i(x + u_i(x)) det(I + grad u_i)            (Jacobian: brightness is conserved)
Pure NumPy/SciPy; frames are processed in parallel (multiprocessing, 'spawn': safe on macOS and Windows)."""
import os
import time
import numpy as np
import scipy.fft as sf
import scipy.ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view as swv

B, ST, SM = 32, 8, 1.2          # block size, default node step, pre-smoothing of the images used for matching
# warps used only for matching are linear (same result, measured: information -0.03%); the stack itself is cubic
MAXD = 6                        # maximum displacement per matching step (px)


class Geom:
    def __init__(self, H, W, step=ST):
        if H < B or W < B:
            raise ValueError('image %dx%d smaller than the block (%d px)' % (H, W, B))
        self.H, self.W, self.st = H, W, step
        self.ny, self.nx = (H - B) // step + 1, (W - B) // step + 1
        self.win = np.outer(np.hanning(B), np.hanning(B)).astype(np.float32)
        self.My, self.Mx = self._interp(H, self.ny, step), self._interp(W, self.nx, step)
        self.Yg, self.Xg = np.mgrid[:H, :W].astype(np.float32)

    @staticmethod
    def _interp(n, m, step):
        # (n x m) matrix of the 1-D cubic spline (mode 'nearest'), node coordinates (x - B/2) / step
        c = (np.arange(n) - B // 2) / step
        return np.stack([nd.map_coordinates(e, [c], order=3, mode='nearest') for e in np.eye(m)], 1).astype(np.float32)

    def up(self, D):
        """node field (2, ny, nx) -> pixel field (2, H, W) (separable, identical to the cubic spline)."""
        return np.stack([self.My @ d @ self.Mx.T for d in D])

    def patches(self, x):
        p = swv(x, (B, B))[::self.st, ::self.st]
        p = p - p.mean(axis=(2, 3), keepdims=True)
        return p * self.win

    def spec(self, x):
        return sf.rfft2(self.patches(nd.gaussian_filter(x, SM)), workers=1)

    def flow(self, A, Rc):
        """A = spec(frame), Rc = conj(spec(reference)) -> displacements at the nodes (2, ny, nx)."""
        c = np.fft.fftshift(sf.irfft2(A * Rc, s=(B, B), workers=1), axes=(2, 3))
        ny, nx = c.shape[:2]
        fl = c.reshape(ny, nx, -1).argmax(-1)
        i, j = np.clip(fl // B, 1, B - 2), np.clip(fl % B, 1, B - 2)
        I, J = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
        z = c[I, J, i, j]
        py = 0.5 * (c[I, J, i - 1, j] - c[I, J, i + 1, j]) / (c[I, J, i - 1, j] - 2 * z + c[I, J, i + 1, j] + 1e-12)
        px = 0.5 * (c[I, J, i, j - 1] - c[I, J, i, j + 1]) / (c[I, J, i, j - 1] - 2 * z + c[I, J, i, j + 1] + 1e-12)
        D = np.stack([i - B // 2 + np.clip(py, -1, 1), j - B // 2 + np.clip(px, -1, 1)])
        D = np.clip(D, -MAXD, MAXD).astype(np.float32)
        return np.stack([nd.gaussian_filter(nd.median_filter(d, 3), 1.0) for d in D])

    def warp(self, f, u, jac=True):
        # jac=False: warp used only for matching -> linear interpolation (faster, same fields)
        g = nd.map_coordinates(f, [self.Yg + u[0], self.Xg + u[1]], order=3 if jac else 1, mode='nearest')
        if jac:
            dyy, dyx = np.gradient(u[0])
            dxy, dxx = np.gradient(u[1])
            g = g * ((1 + dyy) * (1 + dxx) - dyx * dxy)
        return g


def adaptive_weights(G, R, smin=0.5, smax=5.0):
    """per-node smoothing sigma in [smin, smax] (in units of 8 px, whatever the node step), as interpolation
    weights over three fixed levels."""
    smin, smax = smin * ST / G.st, smax * ST / G.st
    gy, gx = np.gradient(nd.gaussian_filter(R / R.mean(), 1.0))
    E = nd.gaussian_filter(gy ** 2 + gx ** 2, 10)
    En = E[np.ix_(G.st * np.arange(G.ny) + B // 2, G.st * np.arange(G.nx) + B // 2)]
    q = En / (En + np.median(En))
    sig = smax + (smin - smax) * np.clip(2 * q, 0, 1)
    lev = np.array([smin, (smin + smax) / 2, smax])
    t = np.clip(np.interp(sig, lev, np.arange(3)), 0, 2)
    return lev, [np.clip(1 - abs(t - i), 0, 1).astype(np.float32) for i in range(3)]


def adsmooth(D, lev, W):
    return sum(w * np.stack([nd.gaussian_filter(x, s, mode='nearest') for x in D]) for w, s in zip(W, lev))


class MemmapLoader:
    """frame j -> float32 / scale, from a uint16 file (n, H, W). Picklable (for 'spawn' workers)."""

    def __init__(self, path, n, H, W, scale):
        self.a = (path, n, H, W, float(scale))
        self.m = None

    def __call__(self, j):
        if self.m is None:
            path, n, H, W, _ = self.a
            self.m = np.memmap(path, np.uint16, 'r', shape=(n, H, W))
        return self.m[j].astype(np.float32) / np.float32(self.a[4])

    def __getstate__(self):
        return {'a': self.a, 'm': None}

    def close(self):
        """release the memory map (on Windows an open map blocks deleting or truncating the file)."""
        self.m = None


class ArrayLoader:
    """frames from an in-memory array (tests, small data)."""

    def __init__(self, F):
        self.F = np.asarray(F, np.float32)

    def __call__(self, j):
        return self.F[j]


# ---------------------------------------------------------------- worker side
_G = {}
_RUN = __import__('itertools').count()     # unique work-file names within a process (Windows: no reuse of a
                                            # name whose old file may still be mapped)


def _init(loader, H, W, Rspec, N, Dprev, dbar, ad=None, step=ST, scale=None):
    _G.clear()
    try:
        if isinstance(Dprev, str):
            Dprev = np.load(Dprev, mmap_mode='r')      # fields on disk (memmap)
        _G.update(load=loader, geo=Geom(H, W, step), Rspec=Rspec, N=N, Dprev=Dprev, dbar=dbar, ad=ad,
                  scale=scale)
    except Exception as e:                             # an exception here would make a Pool respawn workers forever
        _G['error'] = e


def _check():
    if 'error' in _G:
        raise RuntimeError('worker initialisation failed: %r' % _G['error'])


def _flow_job(k):
    _check()
    g, f = _G['geo'], _G['load'](k)
    A = g.spec(f)
    own = A if _G['Dprev'] is None else g.spec(g.warp(f, g.up(_G['Dprev'][k] - _G['dbar']), jac=True))
    Rc = np.conj((_G['N'] * _G['Rspec'] - own) / (_G['N'] - 1))          # exact leave-one-out reference
    D1 = g.flow(A, Rc)
    D2 = g.flow(g.spec(g.warp(f, g.up(D1), jac=False)), Rc)
    return k, D1 + D2


def _stack_job(ks):
    _check()
    g = _G['geo']
    T = np.zeros((g.H, g.W))
    for k in ks:
        d = _G['Dprev'][k] - _G['dbar']
        if _G['ad'] is not None:
            d = adsmooth(d, *_G['ad'])
        T += g.warp(_G['load'](k), g.up(d), jac=True)
    return T


def _drizzle_job(ks):
    """drizzle: pixel p of frame k sees the scene at x = p - u_k(p) (inverse of the warp, to first order);
    its value, times det(I + grad u) (brightness), is splatted bilinearly on a grid `scale` times finer."""
    _check()
    g, s = _G['geo'], _G['scale']
    Hs, Ws = int(round(g.H * s)), int(round(g.W * s))
    acc, cnt = np.zeros(Hs * Ws), np.zeros(Hs * Ws)
    c = (s - 1) / 2                                   # fine-grid coordinate of the centre of input pixel 0
    for k in ks:
        d = _G['Dprev'][k] - _G['dbar']
        if _G['ad'] is not None:
            d = adsmooth(d, *_G['ad'])
        u = g.up(d)
        dyy, dyx = np.gradient(u[0])
        dxy, dxx = np.gradient(u[1])
        f = (_G['load'](k) * ((1 + dyy) * (1 + dxx) - dyx * dxy)).ravel()
        Y = ((g.Yg - u[0]) * s + c).ravel()
        X = ((g.Xg - u[1]) * s + c).ravel()
        y0, x0 = np.floor(Y).astype(np.int64), np.floor(X).astype(np.int64)
        fy, fx = Y - y0, X - x0
        for yy, xx, w in ((y0, x0, (1 - fy) * (1 - fx)), (y0, x0 + 1, (1 - fy) * fx),
                          (y0 + 1, x0, fy * (1 - fx)), (y0 + 1, x0 + 1, fy * fx)):
            ok = (yy >= 0) & (yy < Hs) & (xx >= 0) & (xx < Ws)
            i = yy[ok] * Ws + xx[ok]
            acc += np.bincount(i, w[ok] * f[ok], minlength=Hs * Ws)
            cnt += np.bincount(i, w[ok], minlength=Hs * Ws)
    return acc, cnt


class _Serial:
    """same interface as a Pool, in this process (nproc = 1: easier debugging, no pickling)."""

    def __init__(self, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        _G.clear()
        return False

    def map(self, f, it):
        return [f(x) for x in it]

    def imap_unordered(self, f, it, chunksize=1):
        return (f(x) for x in it)


_ONE_THREAD = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'NUMEXPR_NUM_THREADS')


def _pool(nproc, initargs):
    if nproc <= 1:
        return _Serial(_init, initargs)
    import multiprocessing as mp
    # one thread per worker for the numerical libraries (BLAS etc.): otherwise every worker opens one thread per
    # core and nproc workers oversubscribe the machine. The workers are spawned, so they read these at import.
    for v in _ONE_THREAD:
        os.environ.setdefault(v, '1')
    return _Pool(mp.get_context('spawn').Pool(nproc, initializer=_init, initargs=initargs))


class _Pool:
    """Pool that, leaving the with block, waits for its workers to exit: on Windows the files they map
    stay locked until the processes are gone."""

    def __init__(self, pool):
        self.p = pool

    def __enter__(self):
        return self.p

    def __exit__(self, exc, *a):
        if exc is None:
            self.p.close()
        else:
            self.p.terminate()
        self.p.join()
        return False


def remove_quietly(path, tries=50):
    """delete a work file; on Windows retry for a few seconds while other handles are being released."""
    import gc, time
    for i in range(tries):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            gc.collect()
            time.sleep(0.1)


def stack(loader, ks, H, W, nproc=None, outer=2, adaptive=(0.5, 5.0), log=print, workdir='.', step=ST, drizzle=None):
    """deformation stack of frames loader(k), k in ks (each float32 (H, W), comparable brightness).
    Returns the stack (H, W), the node fields D (indexed by k) and their mean dbar; with drizzle = s (e.g. 1.5, 2)
    also the drizzled stack (round(s H), round(s W)) made with the same fields."""
    ks = [int(k) for k in ks]
    if len(ks) < 3:
        raise ValueError('at least 3 frames are needed')
    nproc = max(1, min(nproc or os.cpu_count() or 1, len(ks)))
    geo = Geom(H, W, step)
    N = len(ks)
    t0 = time.time()
    R = np.zeros((H, W))
    for k in ks:
        R += loader(k)
    R = (R / N).astype(np.float32)
    Dprev = dbar = None
    dbase = os.path.join(workdir, '_lucky_moon_fields_%d_%d' % (os.getpid(), next(_RUN)))
    dfiles = []
    try:
        for it in range(outer):
            dfile = '%s_%d.npy' % (dbase, it)
            dfiles.append(dfile)
            with _pool(nproc, (loader, H, W, geo.spec(R), N, Dprev, dbar, None, step)) as p:
                res = dict(p.imap_unordered(_flow_job, ks, chunksize=4))
            D = np.lib.format.open_memmap(dfile, 'w+', np.float32, (max(ks) + 1, 2, geo.ny, geo.nx))
            for k in ks:
                D[k] = res[k]
            D.flush()
            del res
            dbar = np.mean([D[k] for k in ks], 0)
            del D
            Dprev = dfile
            ad = adaptive_weights(geo, R, *adaptive) if (it == outer - 1 and adaptive) else None
            # many small chunks, handed out dynamically: cores of different speed (performance/efficiency) stay busy
            nch = min(len(ks), 8 * nproc)
            chunks = [ks[i::nch] for i in range(nch)]
            with _pool(nproc, (loader, H, W, None, N, Dprev, dbar, ad, step)) as p:
                R = (sum(p.imap_unordered(_stack_job, chunks)) / N).astype(np.float32)
            log('  pass %d/%d: %.0f s' % (it + 1, outer, time.time() - t0))
        if drizzle:
            with _pool(nproc, (loader, H, W, None, N, Dprev, dbar, ad, step, drizzle)) as p:
                res = list(p.imap_unordered(_drizzle_job, chunks))
            acc, cnt = sum(r[0] for r in res), sum(r[1] for r in res)
            Hs, Ws = int(round(H * drizzle)), int(round(W * drizzle))
            Rd = (acc / np.maximum(cnt, 1e-9)).reshape(Hs, Ws).astype(np.float32)
            Rd[cnt.reshape(Hs, Ws) < 1e-6] = 0
            log('  drizzle x%g: %.0f s (min coverage %.1f frames per fine pixel)'
                % (drizzle, time.time() - t0, cnt.reshape(Hs, Ws)[8:-8, 8:-8].min()))
        M = np.load(dfile, mmap_mode='r')
        D = np.array(M)
        del M
    finally:
        _G.clear()
        for f in dfiles:
            remove_quietly(f)
    if drizzle:
        return R, D, dbar, Rd
    return R, D, dbar
