"""Minimal reader/writer for SER videos (mono, raw Bayer or RGB; 8 or 16 bit)."""
import os
import struct
import numpy as np

HEADER = 178
BAYER = {8: 'RGGB', 9: 'GRBG', 10: 'GBRG', 11: 'BGGR'}


class SER:
    """Memory-mapped SER video. Frames are read lazily, so files of tens of GB are fine."""

    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            h = f.read(HEADER)
        if len(h) < HEADER:
            raise ValueError('%s: too short to be a SER file' % path)
        self.header = h
        (self.lu_id, self.color_id, self.little_endian, self.width, self.height,
         self.depth, self.n) = (int(v) for v in struct.unpack('<7i', h[14:42]))
        self.channels = 3 if self.color_id in (100, 101) else 1
        self.bpp = 1 if self.depth <= 8 else 2
        # most capture programs write LittleEndian = 0 although the data ARE little endian (common SER quirk)
        dt = np.uint8 if self.bpp == 1 else np.dtype('<u2')
        shape = (self.n, self.height, self.width) + ((3,) if self.channels == 3 else ())
        self.frames = np.memmap(path, dtype=dt, mode='r', offset=HEADER, shape=shape)
        self.frame_bytes = self.width * self.height * self.channels * self.bpp
        self.bayer = BAYER.get(self.color_id)

    def __len__(self):
        return self.n

    @property
    def shape(self):
        return self.height, self.width

    def timestamps(self):
        """per-frame timestamps (int64, 100 ns ticks) if the trailer is present, else None."""
        start = HEADER + self.n * self.frame_bytes
        if os.path.getsize(self.path) >= start + 8 * self.n:
            return np.fromfile(self.path, dtype='<i8', count=self.n, offset=start)
        return None

    def rows(self, k, y0=0, h=None, x0=0, w=None):
        """frame k, window [y0:y0+h, x0:x0+w], as float32 at full resolution.
        Colour frames: sum of the channels. Raw Bayer frames are NOT demosaiced (the flat equalises the four
        channels), so the full sensor resolution is kept for monochrome-like processing."""
        h = self.height - y0 if h is None else h
        w = self.width - x0 if w is None else w
        a = np.asarray(self.frames[k, y0:y0 + h, x0:x0 + w], dtype=np.float32)
        if a.ndim == 3:
            a = a.sum(-1)
        return a

    def small(self, k, s=4):
        """frame k binned s x s (for global alignment)."""
        a = self.rows(k)
        H, W = self.height // s * s, self.width // s * s
        return a[:H, :W].reshape(H // s, s, W // s, s).mean((1, 3))


def write_ser(path, frames, color_id=0, depth=16, observer=b'lucky-moon', timestamps=None):
    """write an array of frames (n, H, W) or (n, H, W, 3) as a SER file (uint8 if depth <= 8, else uint16)."""
    frames = np.asarray(frames)
    n, H, W = frames.shape[:3]
    hdr = bytearray(HEADER)
    hdr[:14] = b'LUCAM-RECORDER'
    struct.pack_into('<7i', hdr, 14, 0, color_id, 0, W, H, depth, n)
    hdr[42:82] = observer[:40].ljust(40, b'\0')
    dt = np.uint8 if depth <= 8 else np.dtype('<u2')
    with open(path, 'wb') as f:
        f.write(bytes(hdr))
        f.write(np.ascontiguousarray(frames, dtype=dt).tobytes())
        if timestamps is not None:
            f.write(np.asarray(timestamps, dtype='<i8').tobytes())
