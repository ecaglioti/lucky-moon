"""Command line:  lucky-moon stack VIDEO.ser OUT [options]"""
import argparse
import os
import sys
from . import __version__

STACK_HELP = """Deformation stack of a lunar (or solar, planetary) SER video.

  lucky-moon stack video.ser out/moon                     all frames, common field of all frames
  lucky-moon stack video.ser out/moon --keep 0.5          best 50% of the frames
  lucky-moon stack video.ser out/moon --keep auto         fraction chosen by the information from the halves
  lucky-moon stack video.ser out/moon --dark dark.ser --flat --halves

Outputs: out/moon.fits (linear float32, max = 1), out/moon_16bit.tif; with --halves also out/moon_A.fits and
out/moon_B.fits, two stacks of independent halves of the frames (for SNR(k), lucky-snr, or a Wiener filter)."""


def float_or_auto(s):
    if s == 'auto':
        return s
    v = float(s)
    if not 0 < v <= 1:
        raise argparse.ArgumentTypeError('--keep must be in (0, 1] or "auto"')
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog='lucky-moon', description='Lucky imaging of the Moon: deformation stacking.')
    ap.add_argument('--version', action='version', version='lucky-moon ' + __version__)
    sub = ap.add_subparsers(dest='cmd')
    s = sub.add_parser('stack', help='stack a SER video', description=STACK_HELP,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    s.add_argument('ser', help='input video (.ser)')
    s.add_argument('out', help='output stem (directory/name, without extension)')
    s.add_argument('--keep', type=float_or_auto, default=1.0, metavar='F|auto',
                   help='fraction of best frames (default 1 = all), or "auto"')
    s.add_argument('--fractions', default='0.1,0.25,0.5,0.75,1', help='fractions tried by --keep auto')
    s.add_argument('--tile', type=int, default=256, help='side of the square used by --keep auto (default 256)')
    s.add_argument('--halves', action='store_true', help='also stack two independent halves (_A, _B)')
    s.add_argument('--block', type=int, default=40, help='consecutive frames per block of the halves (default 40)')
    s.add_argument('--dark', metavar='DARK.ser', help='dark video (same exposure and gain): its mean is subtracted')
    s.add_argument('--flat', nargs='?', const='auto', metavar='FILE',
                   help='--flat alone: estimate Bayer channel gains and dust from the video itself; '
                        '--flat FILE: use a flat (FITS, TIFF or .npy, sensor size)')
    s.add_argument('--flat-only', action='store_true', help='with --flat: estimate and save the flat, then stop')
    s.add_argument('--roi', type=int, nargs=4, metavar=('Y0', 'X0', 'H', 'W'),
                   help='field in reference coordinates (default: the part common to all frames)')
    s.add_argument('--offsets', help='.npy (n_frames, 2) with the integer shift of every frame (default: computed)')
    s.add_argument('--idx', help='.npy with the indices of the frames to use (overrides --keep)')
    s.add_argument('--nproc', type=int, default=os.cpu_count(), help='parallel processes (default: all cores)')
    s.add_argument('--passes', type=int, default=2, help='matching passes (default 2)')
    s.add_argument('--step', type=int, default=8, choices=(8, 16),
                   help='node step of the displacement fields in px (default 8; 16 is ~1.6x faster)')
    s.add_argument('--fast', action='store_true',
                   help='--step 16 --passes 1: ~4x faster (on good data: -1.5%% information, invisible differences)')
    s.add_argument('--smin', type=float, default=0.5, help='field smoothing in detailed regions (nodes, default 0.5)')
    s.add_argument('--smax', type=float, default=5.0, help='field smoothing in flat regions (nodes, default 5)')
    s.add_argument('--work', help='temporary work file (default OUT_frames.u16, deleted at the end)')
    a = ap.parse_args(argv)
    if a.cmd is None:
        ap.print_help()
        return 1
    from . import stack
    if a.flat_only and a.flat != 'auto':
        ap.error('--flat-only needs --flat (without a file)')
    try:
        stack.run(a.ser, a.out, roi=a.roi, dark=a.dark, flat=a.flat, flat_only=a.flat_only, offsets=a.offsets,
                  idx=a.idx, keep=a.keep, fractions=[float(x) for x in a.fractions.split(',')], tile=a.tile,
                  halves=a.halves, block=a.block, nproc=a.nproc, outer=1 if a.fast else a.passes, step=16 if a.fast else a.step, smin=a.smin, smax=a.smax,
                  work=a.work, log=lambda t: print(t, flush=True))
    except (ValueError, FileNotFoundError) as e:
        print('error: %s' % e, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
