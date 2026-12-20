"""Noise reduction and the automatic notch: hiss goes down while speech-like sound stays, a steady whistle is cut,
nothing changes with both off, and the output is always as long as the input."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
import cleaner  # noqa: E402

RATE = 48_000


def speech(n, seed=0):
    """Bursts of moving harmonics with gaps, like talking."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    f0 = 140 + 40 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / RATE
    v = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 2.3 * t + rng.uniform(0, 6)) > -0.2).astype(float)
    return 0.3 * v * np.convolve(env, np.ones(960) / 960, mode="same")


def run(c, x, block=1632):
    out = []
    for i in range(0, len(x), block):
        b = x[i:i + block].astype(np.float32)
        y = c.process(b)
        assert len(y) == len(b)
        out.append(y)
    return np.concatenate(out)


def band_power(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum() + 1e-20)


class CleanerTests(unittest.TestCase):
    def test_off_changes_nothing(self):
        x = np.random.default_rng(1).standard_normal(RATE).astype(np.float32)
        self.assertTrue(np.array_equal(run(cleaner.Cleaner(), x), x))

    def test_noise_reduction_lowers_hiss_and_keeps_speech(self):
        n = 6 * RATE
        s = speech(n)
        hiss = 0.05 * np.random.default_rng(2).standard_normal(n)
        c = cleaner.Cleaner()
        c.nr = True
        y = run(c, s + hiss)[RATE * 3:]
        d = cleaner.N + cleaner.HOP                                     # the fixed delay
        s_ref = s[RATE * 3 - d:n - d]
        hiss_ref = hiss[RATE * 3 - d:n - d]
        # in the gaps between words (only hiss), the output is much quieter than the input was
        gaps = np.abs(np.convolve(s_ref, np.ones(480) / 480, mode="same")) < 1e-4
        self.assertGreater(gaps.mean(), 0.1)
        drop = 10 * np.log10(np.mean(hiss_ref[gaps] ** 2) / np.mean(y[gaps] ** 2))
        self.assertGreater(drop, 8.0)
        # speech keeps most of its level
        talk = ~gaps
        kept = 10 * np.log10(np.mean(y[talk] ** 2) / np.mean((s_ref + hiss_ref)[talk] ** 2))
        self.assertGreater(kept, -3.0)

    def test_notch_cuts_a_steady_whistle_not_the_speech(self):
        n = 5 * RATE
        t = np.arange(n) / RATE
        s = speech(n, seed=4)
        whistle = 0.3 * np.sin(2 * np.pi * 1234.0 * t)
        c = cleaner.Cleaner()
        c.notch = True
        y = run(c, s + whistle)[RATE * 2:]
        x = (s + whistle)[RATE * 2:]
        self.assertGreater(band_power(x, 1200, 1270) - band_power(y, 1200, 1270), 20.0)
        self.assertLess(abs(band_power(x, 200, 1000) - band_power(y, 200, 1000)), 3.0)
        self.assertTrue(c.notched)

    def test_turning_it_on_midway_keeps_the_length_and_sound(self):
        n = 2 * RATE
        x = speech(n)
        c = cleaner.Cleaner()
        a = run(c, x[:RATE])
        c.nr = True
        b = run(c, x[RATE:])
        self.assertEqual(len(a) + len(b), n)
        self.assertGreater(np.abs(b).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
