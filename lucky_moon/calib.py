"""Calibration: master dark, and a flat estimated from the video itself.

Model:  frame_k(x) = G(x) * scene(x - off_k),   G = (Bayer channel gains) x (fixed dust spots on the sensor).
Since the scene drifts on the sensor while G stays fixed,  G(x) = median_k frame_k(x) / scene(x - off_k).
Dust can only be separated from the scene if the drift is at least twice the spot diameter (checked)."""
import warnings
import numpy as np
import scipy.ndimage as nd


def master_dark(ser, nmax=300):
    ks = np.linspace(0, ser.n - 1, min(ser.n, nmax)).astype(int)
    return (sum(ser.rows(k) for k in ks) / len(ks)).astype(np.float32)


def shift_frame(f, d):
    """g(x) = f(x + d), d integer; NaN outside the field."""
    g = np.full_like(f, np.nan)
    H, W = f.shape
    dy, dx = int(d[0]), int(d[1])
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    g[yd, xd] = f[ys, xs]
    return g


def cfa_gains(F):
    """gains of the four 2x2 Bayer phases (mean 1) from frames F (n, H, W): ratio to the 4x4 local mean."""
    g = np.ones(F.shape[1:], np.float32)
    loc = np.stack([nd.uniform_filter(f, 4) for f in F])
    for py in (0, 1):
        for px in (0, 1):
            r = F[:, py::2, px::2] / np.maximum(loc[:, py::2, px::2], 1)
            g[py::2, px::2] = np.median(np.nanmedian(r.reshape(len(F), -1), axis=1))
    return g / g.mean()


def estimate_flat(ser, off, dark=0.0, nfr=40, bayer=True, log=print):
    """per-pixel gain G (sensor coordinates, mean ~1): Bayer channels x dust attenuation."""
    warnings.simplefilter('ignore', RuntimeWarning)          # empty regions (sky, borders): NaNs are expected
    nfr = int(max(16, min(nfr, 1.2e9 / (4 * ser.height * ser.width))))   # large frames: fewer frames, bounded memory
    ks = np.linspace(0, ser.n - 1, nfr).astype(int)
    F = np.stack([ser.rows(k) - dark for k in ks]).astype(np.float32)
    cfa = np.ones(F.shape[1:], np.float32)
    if bayer:
        cfa = cfa_gains(F[::6])
        F /= cfa
        log('Bayer channel gains: %s' % np.round([cfa[0, 0], cfa[0, 1], cfa[1, 0], cfa[1, 1]], 3))
    # dust: attenuations only, three passes; the scene is estimated from the frames corrected so far.
    # Only smooth parts of the scene are used: near sharp edges (limb, shadows) the ratio is dominated by seeing.
    dust = np.ones(F.shape[1:], np.float32)
    for _ in range(3):
        Fc = F / dust
        ref = np.nanmean(np.stack([shift_frame(f, off[k]) for f, k in zip(Fc, ks)]), 0)
        del Fc
        med = np.nanmedian(ref)
        r0 = np.nan_to_num(ref, nan=0.0)
        gy, gx = np.gradient(nd.gaussian_filter(r0, 2.0))
        rough = np.hypot(gy, gx) / np.maximum(nd.gaussian_filter(r0, 2.0), 1e-3)
        refm = np.where(rough < 0.03, ref, np.nan)          # relative slope < 3 % per pixel
        Rf = np.stack([shift_frame(refm, -off[k]) for k in ks])
        R = F / Rf
        R[~np.isfinite(R) | (Rf < 0.3 * med)] = np.nan
        del Rf
        with np.errstate(all='ignore'):
            nval = np.isfinite(R).sum(0)
            g = np.nanmedian(R, 0)
        del R
        good = nval >= 8
        g = np.where(np.isfinite(g) & good, g, 1.0)
        if good.any():
            g = g / np.median(g[good])
        g = np.minimum(nd.gaussian_filter(g, 1.0), 1.0)
        lab, nlab = nd.label(g < 0.96)
        area = np.bincount(lab.ravel())
        keep = np.isin(lab, np.nonzero(area >= 80)[0][1:]) if nlab else np.zeros(g.shape, bool)
        wgt = nd.gaussian_filter(nd.binary_dilation(keep, iterations=3).astype(np.float32), 1.5)
        dust = (1 + wgt * (np.clip(g, 0.3, 1.0) - 1)).astype(np.float32)
    lab, nlab = nd.label(dust < 0.97)
    sizes = np.bincount(lab.ravel())[1:]
    dmax = 2 * np.sqrt(sizes.max() / np.pi) if nlab else 0.0
    drift = np.hypot(np.ptp(off[ks, 0]), np.ptp(off[ks, 1]))
    log('dust spots: %d (max attenuation %.0f%%, max diameter ~%.0f px); drift %.0f px'
        % (nlab, 100 * (1 - dust.min()), dmax, drift))
    if nlab and drift < 2 * dmax:
        log('WARNING: drift < 2 x spot diameter: dust and scene cannot be separated, dust correction NOT applied '
            '(a real flat is needed)')
        dust[:] = 1.0
    return cfa * dust
