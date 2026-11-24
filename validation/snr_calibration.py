"""Is the SNR measured from two half-stacks the true SNR?  Synthetic check with seeing correlated in time.

For each realisation: one video of N frames (distortions AR(1) in time, correlation time tau = 8 frames), split into
halves by blocks of 40 consecutive frames, or interleaved (block 1); and, as reference, two independent videos of
N/2 frames each (their stacks are independent by construction). Statistic: geometric mean of SNR(k), 0.05-0.25 c/px.
    pip install .[test];  python validation/snr_calibration.py [n_realisations]
Result (8 realisations): blocks of 40: 34, independent videos: 27, interleaved: 490. The scatter between
realisations is a factor ~2, so 34 vs 27 is within the noise; a small upward bias is expected anyway from the frames
near the block boundaries, which share the seeing (fraction ~ tau/block)."""
import sys
import numpy as np
sys.path.insert(0, 'tests')
import test_lucky_moon as T
from lucky_moon import deform, snr, stack

n, N = 160, 160
S = T.scene(n)
st = lambda F, ks: deform.stack(deform.ArrayLoader(F), ks, n, n, nproc=1, log=lambda s: None)[0]


def level(A, B):
    kb, K, kc, m = snr.snr_halves(A, B)
    sel = (kb > 0.05) & (kb < 0.25)
    return np.exp(np.mean(np.log(np.maximum(K[sel], 1e-3))))


if __name__ == '__main__':
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    out = {40: [], 1: [], 'independent': []}
    for seed in range(R):
        F = T.warped_video(S, N, seed, amp=1.0, corr=16, tau=8, noise=0.1)[0]
        for blk in (40, 1):
            A, B = stack.halves_split(np.arange(N), blk)
            out[blk].append(level(st(F, A), st(F, B)))
        G1 = T.warped_video(S, N // 2, 100 + seed, amp=1.0, corr=16, tau=8, noise=0.1)[0]
        G2 = T.warped_video(S, N // 2, 200 + seed, amp=1.0, corr=16, tau=8, noise=0.1)[0]
        out['independent'].append(level(st(G1, range(N // 2)), st(G2, range(N // 2))))
        print('realisation %d: blocks of 40 %.1f   interleaved %.1f   independent videos %.1f'
              % (seed, out[40][-1], out[1][-1], out['independent'][-1]), flush=True)
    g = lambda r: np.exp(np.mean(np.log(r)))
    print('geometric means: blocks of 40 %.1f   interleaved %.1f   independent videos %.1f'
          % (g(out[40]), g(out[1]), g(out['independent'])))
