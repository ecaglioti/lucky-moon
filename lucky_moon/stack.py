"""From a SER video to a stack: global alignment, calibration, frame selection, deformation stacking, halves."""
import os
import time
import numpy as np
import scipy.ndimage as nd
from .ser import SER
from . import align, calib, deform, io, snr

PAD = 16      # the stack is computed on the field enlarged by PAD px on each side, then cropped: near the edges
              # of the processed window blocks are incomplete and the warp samples outside it (measured on
              # synthetic data: the error grows within ~16 px of the edge)


def quality(f):
    """sharpness of a frame: variance of the Laplacian of Gaussian (sigma 1.5), normalised by brightness^2."""
    return nd.gaussian_laplace(f, 1.5).var() / f.mean() ** 2


def halves_split(ks, block):
    """split the (sorted) frames into two independent halves: alternate blocks of `block` consecutive frames.
    Frames closer than the seeing correlation time stay in the same half, so the noise of A and B is independent."""
    blk = (np.asarray(ks) - ks[0]) // block
    return [list(np.flatnonzero(blk % 2 == h)) for h in (0, 1)]


class Video:
    """a SER video with its calibration (dark, gain) and the global offsets of the frames."""

    def __init__(self, path, dark=None, gain=None, off=None):
        self.ser = SER(path)
        H, W = self.ser.shape
        self.dark = np.zeros((H, W), np.float32) if dark is None else dark
        self.gain = np.ones((H, W), np.float32) if gain is None else gain
        self.off = np.zeros((self.ser.n, 2), int) if off is None else off

    def window(self, k, Y0, X0, H, W):
        """calibrated frame k on the window (Y0, X0, H, W) given in reference coordinates."""
        y, x = Y0 + self.off[k, 0], X0 + self.off[k, 1]
        if y < 0 or x < 0 or y + H > self.ser.height or x + W > self.ser.width:
            raise ValueError('the window leaves frame %d (y=%d, x=%d): use a smaller --roi' % (k, y, x))
        f = self.ser.rows(k, y, H, x, W)
        return (f - self.dark[y:y + H, x:x + W]) / self.gain[y:y + H, x:x + W]

    def extract(self, ks, roi, path):
        """write the window of frames ks to a uint16 work file (one read of the SER); returns a frame loader."""
        Y0, X0, H, W = roi
        f0 = self.window(ks[len(ks) // 2], *roi)
        g = 50000.0 / max(np.percentile(f0, 99.99), 1e-6)     # use the 16-bit range whatever the bit depth
        M = np.memmap(path, np.uint16, 'w+', shape=(len(ks), H, W))
        for j, k in enumerate(ks):
            M[j] = np.clip(np.round(self.window(k, *roi) * g), 0, 65535)
        M.flush()
        scale = float(np.mean([M[j].mean() for j in range(0, len(ks), 10)]))
        del M
        return deform.MemmapLoader(path, len(ks), H, W, scale)


def detailed_tile(img, side):
    """(y, x) corner of the most detailed square of size `side` inside img."""
    g = np.hypot(*np.gradient(nd.gaussian_filter(img, 2)))
    E = nd.uniform_filter(g, side)
    h = side // 2
    E = E[h:img.shape[0] - side + h + 1, h:img.shape[1] - side + h + 1]
    i, j = np.unravel_index(E.argmax(), E.shape)
    return int(i), int(j)


def auto_keep(video, ks_all, q, roi, fractions, block, tile, nproc, workdir, log):
    """choose the fraction of best frames that maximises the information of the stack (bits from the halves),
    on the most detailed tile x tile square of the field.
    The trial stacks use the fast settings (one pass, 16 px node step): only their ranking matters."""
    Y0, X0, H, W = roi
    t = min(tile, H, W) // 8 * 8
    ref = np.mean([video.window(k, *roi) for k in ks_all[::max(1, len(ks_all) // 20)]], 0)
    ty, tx = detailed_tile(ref, t)
    troi = (Y0 + ty, X0 + tx, t, t)
    log('automatic selection on a %d px square at y=%d x=%d (reference coordinates)' % (t, troi[0], troi[1]))
    path = os.path.join(workdir, '_lucky_moon_tile_%d.u16' % os.getpid())
    load = video.extract(ks_all, (troi[0] - PAD, troi[1] - PAD, t + 2 * PAD, t + 2 * PAD), path)
    tp = t + 2 * PAD
    order = np.argsort(q)[::-1]          # positions in ks_all, best first
    rows = []
    try:
        for fr in fractions:
            m = int(round(fr * len(ks_all)))
            if m < 6 * block // 4 and fr < 1:
                continue
            sel = np.sort(order[:m])
            hA, hB = halves_split(np.asarray(ks_all)[sel], block)
            if len(hA) < 3 or len(hB) < 3:
                continue
            A = deform.stack(load, sel[hA], tp, tp, nproc=nproc, workdir=workdir, log=lambda s: None, outer=1, step=16)[0]
            Bh = deform.stack(load, sel[hB], tp, tp, nproc=nproc, workdir=workdir, log=lambda s: None, outer=1, step=16)[0]
            kb, S, kc, n = snr.snr_halves(A[PAD:-PAD, PAD:-PAD], Bh[PAD:-PAD, PAD:-PAD])
            bits = snr.information(kb, S, n)
            rows.append((fr, m, kc, bits))
            log('  keep %4.0f%%  %6d frames   cutoff %.3f cycles/px   information %8.0f bits' % (100 * fr, m, kc, bits))
    finally:
        load.close()
        deform.remove_quietly(path)
    if not rows:
        raise ValueError('too few frames for the automatic selection')
    best = max(rows, key=lambda r: r[3])
    log('-> best: keep %.0f%% (%d frames)' % (100 * best[0], best[1]))
    return best[0], rows


def run(ser_path, out, roi=None, dark=None, flat=None, flat_only=False, offsets=None, idx=None, keep=1.0,
        fractions=(0.1, 0.25, 0.5, 0.75, 1.0), tile=256, halves=False, block=40, nproc=None, outer=2,
        smin=0.5, smax=5.0, work=None, log=print, step=8):
    """the whole `lucky-moon stack` command. keep: fraction of best frames, or 'auto'.
    flat: None, 'auto' (estimated from the video) or the path of a flat image (sensor coordinates)."""
    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(out))
    os.makedirs(out_dir, exist_ok=True)
    video = Video(ser_path)
    S = video.ser
    log('SER: %d frames %dx%d, %s, %d bit' % (S.n, S.width, S.height,
        'Bayer ' + S.bayer if S.bayer else ('RGB' if S.channels == 3 else 'mono'), S.depth))
    if S.n < 3:
        raise ValueError('at least 3 frames are needed')

    # 1) global alignment (integer shifts)
    if offsets is not None:
        video.off = np.load(offsets).astype(int)
    else:
        log('global alignment...')
        video.off = align.global_offsets(S, log=log)
        np.save(out + '_offsets.npy', video.off)
    off = video.off
    if roi is None:
        C = align.common_roi(S.shape, off)
        roi = (C[0] + PAD, C[1] + PAD, C[2] - 2 * PAD, C[3] - 2 * PAD)
        log('drift: dy %d..%d, dx %d..%d px -> field Y0=%d X0=%d H=%d W=%d'
            % (off[:, 0].min(), off[:, 0].max(), off[:, 1].min(), off[:, 1].max(), *roi))
    roi = tuple(int(v) for v in roi)
    proc = (roi[0] - PAD, roi[1] - PAD, roi[2] + 2 * PAD, roi[3] + 2 * PAD)      # processed window
    ok = align.contains(S.shape, off, proc)
    if not ok.any():
        raise ValueError('no frame contains the field (with a %d px margin): use a smaller --roi' % PAD)
    if not ok.all():
        log('%d frames (%.1f%%) do not contain the whole field (drift, vibrations): left out'
            % ((~ok).sum(), 100 * (~ok).mean()))

    # 2) calibration
    if dark is not None:
        video.dark = calib.master_dark(SER(dark))
        log('dark: mean %.1f ADU' % video.dark.mean())
    if flat == 'auto':
        cache = out + '_flat.npy'
        if not flat_only and os.path.exists(cache) and np.load(cache, mmap_mode='r').shape == S.shape:
            video.gain = np.load(cache)
            log('reusing the flat estimated before: %s (delete it to estimate it again)' % cache)
        else:
            log('estimating the flat from the video...')
            video.gain = calib.estimate_flat(S, off, video.dark, bayer=S.bayer is not None, log=log)
            np.save(cache, video.gain)
            io.write_fits(out + '_flat.fits', video.gain, ['flat estimated from the video (Bayer gains x dust)'])
            io.write_tiff16(out + '_flat_16bit.tif', video.gain / video.gain.mean() / 2)
            if flat_only:
                log('flat written: %s_flat.fits, %s_flat_16bit.tif' % (out, out))
                return None
    elif flat is not None:
        G = np.load(flat) if flat.endswith('.npy') else (
            io.read_fits(flat) if flat.lower().endswith(('.fits', '.fit')) else
            __import__('tifffile').imread(flat).astype(np.float64))
        if G.ndim == 3:
            G = G.mean(-1)
        if G.shape != S.shape:
            raise ValueError('flat %s has shape %s, the video %s' % (flat, G.shape, S.shape))
        video.gain = (G / np.median(G)).astype(np.float32)
        video.gain[video.gain < 0.05] = 1.0

    # 3) frame selection
    if idx is not None:
        ks = np.sort(np.load(idx)).astype(int)
        if not ok[ks].all():
            log('%d frames of %s do not contain the field: left out' % ((~ok[ks]).sum(), idx))
            ks = ks[ok[ks]]
        frac_info = 'frames from %s' % idx
    else:
        ks_all = np.flatnonzero(ok)
        if keep == 'auto' or keep < 1:
            log('frame quality...')
            q = np.array([quality(video.window(k, *roi)) for k in ks_all])
            if keep == 'auto':
                keep, _ = auto_keep(video, ks_all, q, roi, fractions, block, tile, nproc, out_dir, log)
            ks = np.sort(ks_all[np.argsort(q)[::-1][:max(3, int(round(keep * len(ks_all))))]])
        else:
            ks = ks_all
        frac_info = 'keep %.0f%%' % (100 * keep)
        np.save(out + '_idx.npy', ks)
    log('frames used: %d' % len(ks))

    # 4) extraction of the field to a work file, then the stack (and the two halves)
    work = work or out + '_frames.u16'
    load = video.extract(ks, proc, work)
    log('extraction: %.0f s (work file %.1f GB)' % (time.time() - t0, len(ks) * proc[2] * proc[3] * 2 / 1e9))
    H, W = proc[2], proc[3]
    crop = lambda a: a[PAD:-PAD, PAD:-PAD]
    hist = ['lucky-moon stack: %s, %d frames, field Y0=%d X0=%d %dx%d' % (os.path.basename(ser_path), len(ks), *roi),
            '%s, blocks %d px step %d, adaptive smoothing %g-%g, %d passes' % (frac_info, deform.B, step,
                                                                                smin, smax, outer)]
    stk = lambda sub: deform.stack(load, sub, H, W, nproc=nproc, outer=outer, adaptive=(smin, smax), log=log,
                                   workdir=out_dir, step=step)[0]
    try:
        if halves:
            hA, hB = halves_split(ks, block)
            R = {}
            for nm, sub in (('A', hA), ('B', hB)):
                log('half %s: %d frames' % (nm, len(sub)))
                R[nm] = crop(stk(sub))
                io.write_fits(out + '_' + nm + '.fits', R[nm] / R[nm].max(),
                              hist + ['half %s: alternate blocks of %d consecutive frames' % (nm, block)])
            stack_img = (R['A'] + align.smoothreg(R['A'], R['B'])) / 2
            kb, Sk, kc, n = snr.snr_halves(R['A'], R['B'])
            log('SNR from the halves: cutoff %.3f cycles/px, information %.0f bits' % (kc, snr.information(kb, Sk, n)))
        else:
            log('stack: %d frames' % len(ks))
            stack_img = crop(stk(range(len(ks))))
    finally:
        load.close()
        del load
        deform.remove_quietly(work)
    io.write_image(out, stack_img, hist)
    log('done in %.1f min -> %s.fits, %s_16bit.tif' % ((time.time() - t0) / 60, out, out))
    return stack_img
