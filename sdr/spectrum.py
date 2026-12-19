"""Spectrum math for 8-bit I/Q from an RTL-SDR. NumPy only. Values are dB relative to full scale (0 dBFS)."""
import numpy as np

# unsigned 8-bit sample -> float in about -1..1 (the dongle's zero is 127.5)
LUT = ((np.arange(256, dtype=np.float32) - 127.5) / 127.5).astype(np.float32)


def iq_from_bytes(raw):
    """Interleaved I,Q bytes -> complex64 samples."""
    a = np.frombuffer(raw, dtype=np.uint8)
    if len(a) % 2:
        a = a[:-1]
    return LUT[a].view(np.complex64)             # I,Q,I,Q floats are already the memory layout of complex64


class Spectrum:
    """Averaged power spectrum. n = FFT size; each call averages as many whole FFTs as the block holds."""

    def __init__(self, n=1024):
        self.n = n
        self.window = np.hanning(n).astype(np.float32)
        self.norm = float(self.window.sum() ** 2)

    def power_db(self, iq):
        """Average power of every whole n-sample chunk in iq, fftshifted (lowest frequency first), in dBFS.
        Returns None when iq is shorter than one FFT."""
        k = len(iq) // self.n
        if k == 0:
            return None
        x = iq[:k * self.n].reshape(k, self.n) * self.window
        s = np.fft.fft(x, axis=1)
        p = np.fft.fftshift((s.real ** 2 + s.imag ** 2).mean(axis=0)) / self.norm
        return (10.0 * np.log10(p + 1e-12)).astype(np.float32)

    def freqs(self, center_hz, rate_hz):
        """Frequency of every bin for the row power_db returns."""
        return center_hz + np.fft.fftshift(np.fft.fftfreq(self.n, 1.0 / rate_hz))


def channel_levels(row_db, center_hz, rate_hz, channels_hz, half_width_hz=6000.0):
    """How far above the noise each channel stands, from one averaged power-spectrum row (dB bins, lowest frequency
    first, the middle bin at center_hz, as Spectrum.power_db returns it). levels[i] is the mean power within
    +-half_width_hz of channels_hz[i], in dB above the noise floor; the floor is the 20th percentile of all bins (most of
    the view is empty, even with all seven weather channels busy). Average plenty of rows first: a single noisy row
    makes an empty channel look several dB up. Returns (levels, noise_db)."""
    row = np.asarray(row_db, dtype=np.float64)
    n = len(row)
    freqs = center_hz + (np.arange(n) - n // 2) * (rate_hz / n)
    power = 10.0 ** (row / 10.0)
    noise = float(np.percentile(row, 20))
    levels = []
    for f in channels_hz:
        sel = np.abs(freqs - f) <= half_width_hz
        levels.append(float(10.0 * np.log10(power[sel].mean())) - noise if sel.any() else -999.0)
    return levels, noise


def resample_to_width(row, width):
    """Pick one value per screen column; the strongest bin when several fall in a column (so narrow peaks stay)."""
    n = len(row)
    if width >= n:
        return row[(np.arange(width) * n // width)]
    edges = (np.arange(width + 1) * n // width)
    return np.maximum.reduceat(row, edges[:-1])


def make_palette():
    """256-entry waterfall colour table: dark blue, blue, cyan, green, yellow, red, white. Shape (256, 3) uint8."""
    stops = [(0.00, (0, 0, 20)), (0.18, (0, 0, 140)), (0.38, (0, 170, 220)), (0.55, (0, 200, 80)),
             (0.72, (240, 230, 40)), (0.88, (240, 60, 20)), (1.00, (255, 255, 255))]
    x = np.linspace(0, 1, 256)
    pos = [s[0] for s in stops]
    return np.stack([np.interp(x, pos, [s[1][c] for s in stops]) for c in range(3)], axis=1).astype(np.uint8)


def to_indices(row_db, floor_db, top_db):
    """dB row -> 0..255 palette indices for the waterfall."""
    span = max(top_db - floor_db, 1.0)
    return np.clip((row_db - floor_db) * (255.0 / span), 0, 255).astype(np.uint8)
