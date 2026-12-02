# lucky-moon

Lucky imaging of the Moon from a SER video: **deformation stacking** with independent half-stacks.

Each frame of a lunar video is distorted differently by the seeing. Instead of cutting the field into
alignment points, lucky-moon measures a smooth displacement field for every frame (block matching on a grid of
nodes every 8 px), warps the frame onto the mean geometry and averages. The field is smoothed adaptively: tightly
where the Moon is detailed, stiffly where it is flat, so the warp does not chase the noise.

```bash
pip install git+https://github.com/ecaglioti/lucky-moon
lucky-moon stack video.ser out/moon --keep auto --halves
```

Outputs: `out/moon.fits` (linear, float32) and `out/moon_16bit.tif`; with `--halves` also `out/moon_A.fits` and
`out/moon_B.fits`, two stacks of independent halves of the frames.

## Example

400 frames of a lunar video (Ptolemaeus region, 640 x 640 crop of an 8-bit colour sensor), best 300 frames
(`--keep auto`), with and without the deformation; the same frames in both cases:

```bash
lucky-moon stack crateri_test.ser esempio --keep auto --halves
```

![one frame, mean with global alignment, lucky-moon stack](docs/example_images.png)

The gain is measured, not judged by eye: SNR(k) from the two independent halves (see
[lucky-snr](https://github.com/ecaglioti/lucky-snr)). The deformation stack keeps signal above the noise up to
k = 0.120 cycles/px against 0.096 for the plain mean, and carries 48% more information
($\sum_{\text{modes}}\log_2(1+\mathrm{SNR})$: 22 000 vs 14 900 bits).

![SNR(k) from the halves](docs/example_snr.png)

### Second example: H-alpha, full resolution

Data courtesy of Graeme H (Sky-Watcher Evostar 72ED with flattener, QHY294M Pro, Antlia EDGE H-alpha 4.5 nm,
SharpCap): an H-alpha video of the Moon, 9 April 2025, 4817 frames of 4168 x 2824 px at 16 bit, all frames kept,
field 1752 x 1640 px.

```bash
lucky-moon stack "Moon, April 9 2025, H-alpha.ser" ha --halves
```

A frame of median sharpness against the stack, same linear stretch, no sharpening:

![one frame against the lucky-moon stack](docs/example_ha_overview.png)

The orange square at full size:

![detail](docs/example_ha_detail.png)

## How it works

For frame $f_i$ and the current stack $R$ (leave-one-out: $R_i = (N R - f_i)/(N-1)$, so a frame is never matched
against itself):

$$D_i = \mathrm{match}(f_i, R_i) + \mathrm{match}\big(f_i(x + u(D_1)), R_i\big)$$

on $32\times32$ blocks every 8 px, two passes (each pass uses the new stack as reference). Then

$$d_i = D_i - \tfrac1N \textstyle\sum_j D_j \qquad \text{(mean geometry: the stack is not distorted)}$$

$$S(x) = \frac1N \sum_i f_i\big(x + u_i(x)\big)\,\det\big(I + \nabla u_i(x)\big)$$

where $u_i$ is the cubic-spline interpolation of $d_i$, smoothed node by node with
$\sigma = \sigma_{\max} + (\sigma_{\min}-\sigma_{\max})\min(2q, 1)$, $q = E/(E + \mathrm{median}\,E)$,
$E = G_{10} * |\nabla G_1 * R|^2$. The Jacobian keeps the brightness unchanged.

**Global alignment and field**: integer shifts by cross-correlation of band-passed, windowed, $4\times4$ binned
frames (sudden jumps between consecutive frames, from mount vibrations, are real and are kept). The field is the part
of the sky contained in 99% of the frames (or `--roi`); the few frames displaced by a vibration that do not contain it
are left out, instead of shrinking the field for all the others. The stack is computed on the field enlarged by
16 px on each side and then cropped, because near the edges of the processed window the blocks are incomplete and the
warp samples outside it.

**Halves**: the frames are split into alternate blocks of `--block` consecutive frames (default 40). Frames closer in
time than the seeing correlation time share the same distortions, so blocks keep the noise of A and B independent.
From A and B one gets the SNR of the full stack at every spatial frequency,

$$\mathrm{SNR}(k) = \frac{\mathrm{Re}\langle F_A F_B^*\rangle_k}{\langle |F_A - F_B|^2\rangle_k / 4},$$

the input of a Wiener filter, and of [lucky-snr](https://github.com/ecaglioti/lucky-snr) for comparing stacks.

**`--keep auto`**: frames are ranked by sharpness (variance of the Laplacian of Gaussian). On the most detailed
256 px square, halves are stacked for several fractions of best frames (`--fractions`, default 10, 25, 50, 75,
100 %), and the fraction with the most information $\sum_{\text{modes}} \log_2(1 + \mathrm{SNR})$ is used for the
whole field.

**Calibration** (optional):
- `--dark DARK.ser` subtracts the mean of a dark video (same exposure and gain).
- `--flat` estimates a flat from the video itself. Since the Moon drifts on the sensor while the gain $G$ is fixed,
  $\mathrm{frame}_k(x) = G(x)\,\mathrm{scene}(x - o_k)$ gives $G = \mathrm{median}_k\, \mathrm{frame}_k(x)/\mathrm{scene}(x - o_k)$.
  The flat contains the gains of the four Bayer channels (raw colour videos are stacked at full sensor resolution,
  without demosaicing) and the dust spots, which are corrected only if the drift is at least twice their diameter
  (checked). `--flat FILE` uses a real flat instead.

## Options

```
lucky-moon stack VIDEO.ser OUT
    --keep F|auto      fraction of best frames (default 1 = all)
    --halves           also stack two independent halves (_A, _B); --block N frames per block (default 40)
    --dark DARK.ser    subtract a master dark
    --flat [FILE]      flat estimated from the video, or from FILE; --flat-only: estimate it and stop
    --roi Y0 X0 H W    field (reference coordinates); default: the part common to all frames
    --offsets, --idx   reuse global shifts / a frame selection (.npy, written by a previous run)
    --nproc N          parallel processes (default: all cores)
    --passes, --smin, --smax   matching passes (2) and field smoothing (0.5 to 5 nodes of 8 px)
    --step 8|16        node step of the fields (default 8)
    --fast             --step 16 --passes 1: ~4x faster
```

A temporary work file with the frames of the field (2 bytes per pixel per frame) is written next to the output and
deleted at the end. Time: about 0.5 s of CPU per frame for a 600 x 600 field (divided by the number of cores);
with `--fast` about 4 times less. On a good H-alpha video (4817 frames) `--fast` lost 1.5% of the information
measured from the halves, with differences of 0.04% rms in the image.

## Planned

`lucky-moon sharpen` (Wiener filter from the halves, PSF measured on the limb and shadows), colour, mosaics.

## Tests

```bash
pip install .[test]
pytest tests
```

The tests use synthetic videos: a known crater field seen through random smooth distortions, drift, blur, noise and
fixed sensor patterns. They check, against the known truth, the measured displacement fields, the geometry and
brightness of the stack, and that the SNR from the halves equals the SNR of truly independent data. Results, and
checks on a real lunar video: [validation/README.md](validation/README.md).

## License

MIT. Developed with the help of Claude (Anthropic).
