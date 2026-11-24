# Validation

Checks beyond the unit tests (`tests/`), with their results.

## Synthetic data (known truth) — also in `tests/`

| check | result |
|---|---|
| displacement fields measured vs true (30 frames, rms field 1.34 px) | rms error 0.15 px |
| stack geometry | the mean geometry of the frames, $S(x + \bar u)$ |
| brightness, frames $S(x+u_i)\det(I+\nabla u_i)$, low-pass relative error | 0.4 % (0.6 % without the Jacobian; one frame: 10 %) |
| fine detail (band-pass 0.7–2 px) vs plain mean of the frames | NCC 0.98 vs 0.92 |
| SNR from halves vs two independent videos (`snr_calibration.py`, 8 realisations, geometric mean of SNR(k)) | blocks of 40: 34, independent: 27 (scatter ~x2 per realisation); interleaved frames: 490 |

## Real data: 400 frames of a lunar video (640 x 640, three craters), best 50 %

Null test: halves by blocks of different lengths. Frames closer than the seeing correlation time are not independent,
so very short blocks must inflate the SNR; above the correlation time the estimate must not depend on the block.

| block (frames) | 1 | 10 | 40 | 80 |
|---|---|---|---|---|
| information (bits) | 22079 | 18951 | 19605 | 19159 |

Global alignment: on this crop, plain phase correlation of the raw frames locks onto fixed sensor patterns for many
frames (errors of ~20 px); band-passed, windowed correlation fixes it: information 13054 -> 22333 bits (same frames).
Isolated jumps of 10–28 px between consecutive frames in the full video are real (mount vibrations): after the jump
the frame matches its neighbours within 0–4 px, as ordinary frames do.
