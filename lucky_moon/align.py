"""Global alignment of the frames (integer shifts) and smooth registration of one image on another."""
import numpy as np
import scipy.ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view as swv


def shift_int(a, b):
    """integer shift d = (dy, dx) such that a(x) ~ b(x - d), by phase correlation."""
    A = np.fft.fft2(a - a.mean())
    Bf = np.fft.fft2(b - b.mean())
    X = A * np.conj(Bf)
    c = np.fft.ifft2(X / (abs(X) + 1e-9)).real
    i = np.array(np.unravel_index(c.argmax(), c.shape))
    n = np.array(c.shape)
    return np.where(i > n // 2, i - n, i)


def _prep(a, w):
    """band-pass (removes slow illumination and pixel noise / fixed patterns) and Hann window."""
    a = nd.gaussian_filter(a, 1.0) - nd.gaussian_filter(a, 8.0)
    return (a - a.mean()) * w


def global_offsets(ser, binning=4, log=print):
    """offset (dy, dx) of every frame w.r.t. the middle one, in full-resolution pixels:
    the scene point at p in the reference is at p + off[k] in frame k.
    Cross-correlation of band-passed, Hann-windowed, binned frames (plain phase correlation of raw frames locks
    onto fixed sensor patterns and the frame edges, giving spurious zero shifts)."""
    ref = ser.small(ser.n // 2, binning)
    w = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    Fr = np.conj(np.fft.fft2(_prep(ref, w)))
    n = np.array(ref.shape)
    off = np.zeros((ser.n, 2), int)
    for k in range(ser.n):
        c = np.real(np.fft.ifft2(np.fft.fft2(_prep(ser.small(k, binning), w)) * Fr))
        i = np.array(np.unravel_index(c.argmax(), c.shape))
        off[k] = binning * np.where(i > n // 2, i - n, i)
        if k and k % 1000 == 0:
            log('  aligned %d/%d frames' % (k, ser.n))
    # no smoothing in time: isolated jumps of 10-30 px between consecutive frames are real (mount vibrations,
    # checked on real videos: after the jump the frame matches its neighbours)
    return off


def common_roi(shape, off, margin=8, multiple=8, coverage=0.99):
    """(Y0, X0, H, W): the largest window, in reference coordinates, contained in a fraction `coverage` of the
    frames (the rare frames displaced by a vibration do not shrink the field for all the others)."""
    Hs, Ws = shape
    q = (1 - coverage) / 2
    lo = np.quantile(off, q, axis=0, method='inverted_cdf').astype(int)
    hi = np.quantile(off, 1 - q, axis=0, method='inverted_cdf').astype(int)
    Y0, X0 = int(-lo[0] + margin), int(-lo[1] + margin)
    H = int((Hs - (hi[0] - lo[0]) - 2 * margin) // multiple * multiple)
    W = int((Ws - (hi[1] - lo[1]) - 2 * margin) // multiple * multiple)
    if H < 96 or W < 96:
        raise ValueError('the drift (%d x %d px) leaves no common field: use --roi or fewer frames'
                         % (hi[0] - lo[0], hi[1] - lo[1]))
    return Y0, X0, H, W


def contains(shape, off, roi):
    """boolean per frame: does the frame contain the window roi (reference coordinates)?"""
    Y0, X0, H, W = roi
    y, x = Y0 + off[:, 0], X0 + off[:, 1]
    return (y >= 0) & (x >= 0) & (y + H <= shape[0]) & (x + W <= shape[1])


def smoothreg(g, r, B=64, ST=16, sm=2.0):
    """r warped onto g with a smooth displacement field (64-px blocks, step 16)."""
    H, W = g.shape
    w = np.outer(np.hanning(B), np.hanning(B))
    a = swv(nd.gaussian_filter(g, sm), (B, B))[::ST, ::ST]
    b = swv(nd.gaussian_filter(r, sm), (B, B))[::ST, ::ST]
    a = (a - a.mean(axis=(2, 3), keepdims=True)) * w
    b = (b - b.mean(axis=(2, 3), keepdims=True)) * w
    c = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))), axes=(2, 3))
    ny, nx = c.shape[:2]
    fl = c.reshape(ny, nx, -1).argmax(-1)
    i, j = np.clip(fl // B, 1, B - 2), np.clip(fl % B, 1, B - 2)
    I, J = np.meshgrid(range(ny), range(nx), indexing='ij')
    z = c[I, J, i, j]
    py = 0.5 * (c[I, J, i - 1, j] - c[I, J, i + 1, j]) / (c[I, J, i - 1, j] - 2 * z + c[I, J, i + 1, j] + 1e-12)
    px = 0.5 * (c[I, J, i, j - 1] - c[I, J, i, j + 1]) / (c[I, J, i, j - 1] - 2 * z + c[I, J, i, j + 1] + 1e-12)
    D = np.stack([i - B // 2 + np.clip(py, -1, 1), j - B // 2 + np.clip(px, -1, 1)])
    D = np.stack([nd.gaussian_filter(nd.median_filter(x, 3), 3.0) for x in D])
    gy, gx = np.meshgrid((np.arange(H) - B // 2) / ST, (np.arange(W) - B // 2) / ST, indexing='ij')
    U = np.stack([nd.map_coordinates(x, [gy, gx], order=3, mode='nearest') for x in D])
    Y, X = np.mgrid[:H, :W].astype(float)
    return nd.map_coordinates(r, [Y - U[0], X - U[1]], order=3, mode='nearest')
