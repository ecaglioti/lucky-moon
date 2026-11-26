# Changelog

## 0.1.0

First public version: `lucky-moon stack`.
- SER input (mono, raw Bayer, RGB; 8 or 16 bit), global alignment robust to fixed sensor patterns (real frame-to-frame jumps from mount vibrations are kept).
- Field contained in 99% of the frames, processed with a 16 px margin that is cropped from the outputs.
- Deformation stacking with adaptive smoothing of the displacement fields, mean geometry, Jacobian.
- Independent half-stacks (alternate blocks of consecutive frames) and SNR(k) / information from them.
- `--keep auto`: fraction of best frames chosen by the information from the halves.
- `--fast` (16 px node step, one pass, ~4x faster); linear interpolation for the warps used only in matching;
  `--keep auto` trials always use the fast settings.
- Workers use one thread each for the numerical libraries (no oversubscription).
- FITS rows in SER order (no flip): FITS and TIFF look the same in PixInsight.
- Dark subtraction; flat (Bayer channel gains and dust) estimated from the video, or from a file.
