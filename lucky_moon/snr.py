"""SNR(k) of a stack from two independent half-stacks A and B (as in lucky-snr).

    SNR(k) = Re<F_A F_B*>_k / ( <|F_A - F_B|^2>_k / 4 )      (B registered on A, Hann window)
is the SNR of the full stack (A + B)/2 on the ring |k|; the information is  I = sum_modes log2(1 + SNR)."""
import numpy as np
from .align import smoothreg


def snr_halves(A, B, border=24, dk=0.004, grid_halfwidth=7.5):
    """returns k, SNR(k), cutoff k_c (first k > 0.05 with SNR < 1), modes per ring.
    Modes within +-grid_halfwidth degrees of the pixel axes are left out (fixed sensor patterns live there)."""
    Br = smoothreg(A, B)
    A = A / A.mean()
    Br = Br / Br.mean()
    bd = min(border, min(A.shape) // 8)
    a, b = A[bd:-bd, bd:-bd], Br[bd:-bd, bd:-bd]
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    FA, FB = np.fft.fft2((a - a.mean()) * w), np.fft.fft2((b - b.mean()) * w)
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing='ij')
    K = np.hypot(ky, kx)
    ang = np.degrees(np.arctan2(ky, kx)) % 90
    keep = (ang > grid_halfwidth) & (ang < 90 - grid_halfwidth)
    kb = np.arange(0, 0.5, dk)
    S, n = np.zeros(len(kb)), np.zeros(len(kb))
    C, E = np.real(FA * np.conj(FB)), abs(FA - FB) ** 2 / 4
    for i, k0 in enumerate(kb):
        m = (abs(K - k0) < dk) & keep
        n[i] = ((abs(K - k0) < dk / 2) & keep).sum() / 2
        if m.any():
            S[i] = max(C[m].mean() / max(E[m].mean(), 1e-300), 0)
    S = np.convolve(S, np.ones(3) / 3, 'same')
    S[0] = S[1]
    below = (S < 1) & (kb > 0.05)
    icut = np.argmax(below) if below.any() else len(kb) - 1
    S[icut:] = 0
    return kb, S, kb[icut], n


def information(kb, S, n):
    """information content in bits: sum over Fourier modes of log2(1 + SNR)."""
    return float(np.sum(n * np.log2(1 + S)))
