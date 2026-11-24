"""Synthetic tests: a known scene, seen through random smooth distortions, drift, blur and noise."""
import os
import numpy as np
import scipy.ndimage as nd
import pytest
from lucky_moon import ser, align, calib, deform, stack, io, snr


def scene(n=256, seed=0):
    """crater field on a smooth background, mean ~1."""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n].astype(float)
    s = 1 + 0.3 * nd.gaussian_filter(r.standard_normal((n, n)), 20) * 20
    for _ in range(60):
        cy, cx, R = r.uniform(0, n), r.uniform(0, n), r.uniform(2, 14)
        d = np.hypot(y - cy, x - cx) / R
        s += 0.35 * (np.exp(-((d - 1) / 0.15) ** 2) - 0.6 * (d < 1) * (1 - d ** 2))
    s += 0.05 * nd.gaussian_filter(r.standard_normal((n, n)), 1.0) * 3
    return s / s.mean()


def distorted(S, rng, amp=1.2, corr=24, blur=1.0, shift=(0, 0)):
    """S(x + u(x) + shift) blurred: u a random smooth field of rms ~amp px."""
    n = S.shape[0]
    u = np.stack([nd.gaussian_filter(rng.standard_normal((n, n)), corr) for _ in range(2)])
    u *= amp / u.std()
    Y, X = np.mgrid[:n, :n].astype(float)
    g = nd.map_coordinates(S, [Y + u[0] + shift[0], X + u[1] + shift[1]], order=3, mode='nearest')
    return nd.gaussian_filter(g, blur)


def make_video(path, S, nfr=48, side=160, drift=6, noise=0.02, seed=1, bad=()):
    rng = np.random.default_rng(seed)
    c = (S.shape[0] - side) // 2
    F, shifts = [], []
    for k in range(nfr):
        sh = np.round(drift * np.array([np.sin(k / 9), np.cos(k / 13)])).astype(int)
        g = distorted(S, rng, blur=3.0 if k in bad else 1.0, shift=sh)[c:c + side, c:c + side]
        g = g + noise * rng.standard_normal(g.shape)
        F.append(np.clip(g * 20000, 0, 65535))
        shifts.append(sh)
    ser.write_ser(path, np.array(F).astype(np.uint16))
    return np.array(shifts), c


def bandpass_ncc(a, b, s1=0.7, s2=2.0):
    fa = nd.gaussian_filter(a, s1) - nd.gaussian_filter(a, s2)
    fb = nd.gaussian_filter(b, s1) - nd.gaussian_filter(b, s2)
    fa, fb = fa - fa.mean(), fb - fb.mean()
    return float((fa * fb).sum() / np.sqrt((fa * fa).sum() * (fb * fb).sum()))


def test_ser_roundtrip(tmp_path):
    F = (np.arange(3 * 5 * 7) % 65000).reshape(3, 5, 7).astype(np.uint16)
    p = str(tmp_path / 'a.ser')
    ser.write_ser(p, F, timestamps=[1, 2, 3])
    S = ser.SER(p)
    assert (S.n, S.height, S.width) == (3, 5, 7)
    assert np.array_equal(S.rows(1), F[1].astype(np.float32))
    assert np.array_equal(S.rows(2, 1, 2, 3, 4), F[2, 1:3, 3:7])
    assert list(S.timestamps()) == [1, 2, 3]


def test_fits_roundtrip(tmp_path):
    a = np.random.default_rng(0).random((20, 30))
    io.write_fits(str(tmp_path / 'a.fits'), a, ['test'])
    assert np.allclose(io.read_fits(str(tmp_path / 'a.fits')), a, atol=1e-6)


def test_shift_int():
    S = scene(128)
    b = np.roll(S, (5, -7), (0, 1))
    assert list(align.shift_int(b, S)) == [5, -7]


def test_global_offsets(tmp_path):
    S = scene()
    p = str(tmp_path / 'v.ser')
    shifts, _ = make_video(p, S, nfr=12)
    off = align.global_offsets(ser.SER(p), log=lambda s: None)
    # frame k shows S(x + sh_k): the scene point at p in frame 6 (reference) is at p - (sh_k - sh_6) in frame k
    expect = -(shifts - shifts[12 // 2])
    assert np.abs(off - expect).max() <= 4          # binned (4x) alignment: integer accuracy at full resolution ~2 px


def test_deformation_stack_beats_plain_mean():
    S = scene()
    rng = np.random.default_rng(3)
    F = np.array([distorted(S, rng, amp=1.5) + 0.02 * rng.standard_normal(S.shape) for _ in range(30)],
                 np.float32)
    R, D, dbar = deform.stack(deform.ArrayLoader(F), range(len(F)), *S.shape, nproc=1, log=lambda s: None)
    truth = nd.gaussian_filter(S, 1.0)
    m = 24
    ncc_def = bandpass_ncc(R[m:-m, m:-m], truth[m:-m, m:-m])
    ncc_mean = bandpass_ncc(F.mean(0)[m:-m, m:-m], truth[m:-m, m:-m])
    assert ncc_def > 0.96                  # fine detail (band-pass 0.7-2 px) recovered
    assert ncc_def > ncc_mean + 0.04       # plain mean of the frames: blurred by the distortions
    # mean geometry: the stack is not shifted with respect to the scene
    assert np.abs(align.shift_int(R, truth)).max() == 0


def test_halves_are_alternate_blocks():
    ks = np.arange(0, 200, 2)              # every other frame selected
    A, B = stack.halves_split(ks, 40)
    assert set(A).isdisjoint(B) and len(A) + len(B) == len(ks)
    blocks_A = set(ks[A] // 40)
    blocks_B = set(ks[B] // 40)
    assert blocks_A == {0, 2, 4} and blocks_B == {1, 3}


def test_cfa_gains():
    S = scene(128)
    gains = np.ones_like(S)
    gains[0::2, 0::2], gains[1::2, 1::2] = 1.2, 0.8
    F = np.array([S * gains * 1000] * 3, np.float32)
    g = calib.cfa_gains(F)
    assert abs(g[0, 0] / g[0, 1] - 1.2) < 0.03 and abs(g[1, 1] / g[0, 1] - 0.8) < 0.03


def test_snr_halves_detects_signal():
    S = scene(128)
    r = np.random.default_rng(5)
    A = S + 0.05 * r.standard_normal(S.shape)
    B = S + 0.05 * r.standard_normal(S.shape)
    kb, K, kc, n = snr.snr_halves(A, B)
    assert kc > 0.1 and snr.information(kb, K, n) > 0


def test_full_pipeline_with_halves(tmp_path):
    S = scene()
    p = str(tmp_path / 'moon.ser')
    make_video(p, S, nfr=40)
    out = str(tmp_path / 'res' / 'moon')
    img = stack.run(p, out, halves=True, block=5, keep=0.75, nproc=2, log=lambda s: None)
    for suffix in ('.fits', '_16bit.tif', '_A.fits', '_B.fits', '_offsets.npy', '_idx.npy'):
        assert os.path.exists(out + suffix), suffix
    assert not os.path.exists(out + '_frames.u16')
    A, B = io.read_fits(out + '_A.fits'), io.read_fits(out + '_B.fits')
    assert A.shape == B.shape == img.shape
    kb, K, kc, n = snr.snr_halves(A, B)
    assert kc > 0.08
    assert len(np.load(out + '_idx.npy')) == 30


def test_auto_keep_prefers_sharp_frames(tmp_path):
    S = scene()
    p = str(tmp_path / 'moon.ser')
    make_video(p, S, nfr=40, bad=set(range(1, 40, 2)), noise=0.005)     # half of the frames badly blurred
    out = str(tmp_path / 'moon')
    stack.run(p, out, keep='auto', fractions=(0.5, 1.0), block=4, tile=96, nproc=1, log=lambda s: None)
    ks = np.load(out + '_idx.npy')
    assert len(ks) == 20 and np.all(ks % 2 == 0)       # the sharp half, exactly


def test_cli_help():
    from lucky_moon.cli import main
    with pytest.raises(SystemExit):
        main(['stack', '--help'])


def test_global_offsets_ignore_fixed_pattern(tmp_path):
    """a fixed sensor pattern (columns, hot pixels) must not pull the alignment to zero shift."""
    S = scene()
    rng = np.random.default_rng(7)
    pattern = (0.03 * rng.standard_normal(160))[None, :] + 0.3 * (rng.random((160, 160)) > 0.999)
    F, shifts = [], []
    for k in range(12):
        sh = np.array([((k * 5) % 17) - 8, ((k * 7) % 19) - 9])
        g = distorted(S, rng, amp=0.5, shift=sh)[48:208, 48:208] + pattern
        F.append(np.clip(g * 20000, 0, 65535))
        shifts.append(sh)
    p = str(tmp_path / 'v.ser')
    ser.write_ser(p, np.array(F).astype(np.uint16))
    off = align.global_offsets(ser.SER(p), log=lambda s: None)
    expect = -(np.array(shifts) - shifts[6])
    assert np.abs(off - expect).max() <= 4


def test_global_offsets_keep_real_jumps(tmp_path):
    """isolated jumps of the field between consecutive frames (mount vibrations) are real and must be kept."""
    S = scene()
    rng = np.random.default_rng(9)
    shifts = [np.array([0, 0])] * 10
    shifts[4] = np.array([24, -20])
    F = [np.clip(distorted(S, rng, amp=0.5, shift=sh)[48:208, 48:208] * 20000, 0, 65535) for sh in shifts]
    p = str(tmp_path / 'v.ser')
    ser.write_ser(p, np.array(F).astype(np.uint16))
    off = align.global_offsets(ser.SER(p), log=lambda s: None)
    assert np.abs(off[4] - np.array([-24, 20])).max() <= 4


def test_field_ignores_rare_vibrations(tmp_path):
    """one frame displaced by a large vibration is left out instead of shrinking the field of all the others;
    the output has exactly the requested field."""
    S = scene()
    rng = np.random.default_rng(11)
    shifts = [np.array([0, 0])] * 30
    shifts[10] = np.array([40, 0])
    F = [np.clip(distorted(S, rng, amp=0.5, shift=sh)[48:208, 48:208] * 20000, 0, 65535) for sh in shifts]
    p = str(tmp_path / 'v.ser')
    ser.write_ser(p, np.array(F).astype(np.uint16))
    off = align.global_offsets(ser.SER(p), log=lambda s: None)
    assert align.common_roi((160, 160), off, coverage=0.9)[2] >= 136      # the jump of 1 frame in 30 costs nothing
    assert align.common_roi((160, 160), off)[2] <= 104                    # unless every frame must be kept
    Y0, X0, H, W = align.common_roi((160, 160), off)
    out = str(tmp_path / 'm')
    img = stack.run(p, out, nproc=1, log=lambda s: None)
    assert img.shape == (H - 2 * stack.PAD, W - 2 * stack.PAD)
    img2 = stack.run(p, out + '2', roi=(40, 40, 64, 80), nproc=1, log=lambda s: None)
    assert img2.shape == (64, 80)
