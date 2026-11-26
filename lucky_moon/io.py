"""FITS (float32, no astropy needed) and 16-bit TIFF output.

Rows are written in the order of the SER frames (first row = top of the frame), with no flip: PixInsight shows
the FITS the same way as the TIFF. (Viewers that follow the FITS convention strictly, with the first row at the
bottom, e.g. DS9, show it upside down.)"""
import numpy as np


def write_fits(path, a, history=()):
    a = np.asarray(a, dtype='>f4')
    cards = ['SIMPLE  =                    T', 'BITPIX  =                  -32', 'NAXIS   =                    2',
             'NAXIS1  = %20d' % a.shape[1], 'NAXIS2  = %20d' % a.shape[0]]
    cards += ['HISTORY ' + h[i:i + 72] for h in history for i in range(0, len(h), 72)] + ['END']
    hdr = ''.join(c.ljust(80) for c in cards).encode('ascii')
    hdr += b' ' * (-len(hdr) % 2880)
    data = a.tobytes()
    data += b'\0' * (-len(data) % 2880)
    with open(path, 'wb') as f:
        f.write(hdr + data)


def read_fits(path):
    """2-D float64 image (a 3-D cube is averaged over its planes)."""
    with open(path, 'rb') as f:
        b = f.read()
    i, cards = 0, {}
    while True:
        blk = b[i:i + 2880].decode('ascii', 'ignore')
        i += 2880
        end = False
        for j in range(0, 2880, 80):
            c = blk[j:j + 80]
            if c[:8].strip() == 'END':
                end = True
                break
            if c[8:10] == '= ':
                cards[c[:8].strip()] = c[10:].split('/')[0].strip()
        if end:
            break
    bp, W, H = int(cards['BITPIX']), int(cards['NAXIS1']), int(cards['NAXIS2'])
    nz = int(cards.get('NAXIS3', 1)) if int(cards['NAXIS']) > 2 else 1
    dt = {-32: '>f4', -64: '>f8', 16: '>i2', 32: '>i4', 8: 'u1'}[bp]
    a = np.frombuffer(b[i:i + W * H * nz * np.dtype(dt).itemsize], dt).astype(float)
    a = a * float(cards.get('BSCALE', 1)) + float(cards.get('BZERO', 0))
    return a.reshape(nz, H, W).mean(0)


def write_tiff16(path, a):
    """a in [0, 1] -> 16-bit TIFF."""
    import tifffile
    tifffile.imwrite(path, np.round(np.clip(a, 0, 1) * 65535).astype(np.uint16))


def write_image(stem, a, history=()):
    """<stem>.fits (linear float32) and <stem>_16bit.tif, both normalised to max = 1."""
    a = np.asarray(a, dtype=np.float64)
    a = a / a.max()
    write_fits(stem + '.fits', a, history)
    write_tiff16(stem + '_16bit.tif', a)
