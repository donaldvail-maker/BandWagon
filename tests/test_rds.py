"""RDS: a station's name and RadioText, built here the way a station sends them, come back out of the decoder, both
from the composite signal and through the whole FM receiver."""
import os
import sys
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
import demod  # noqa: E402
import rds  # noqa: E402

PS = "KTST FM "
RT = "Testing the RDS decoder\r"


def groups(pi=0x1234, pty=10):
    """One round of 0A groups (the name, 2 letters each) and 2A groups (the text, 4 letters each), as 16-bit words."""
    out = []
    for seg in range(4):
        b = (0 << 12) | (pty << 5) | seg
        out.append((pi, b, 0xE0CD, (ord(PS[2 * seg]) << 8) | ord(PS[2 * seg + 1])))
    text = RT + " " * (-len(RT) % 4)
    for seg in range(len(text) // 4):
        b = (2 << 12) | (pty << 5) | seg
        c4 = [ord(ch) for ch in text[4 * seg:4 * seg + 4]]
        out.append((pi, b, (c4[0] << 8) | c4[1], (c4[2] << 8) | c4[3]))
    return out


def bitstream(rounds):
    bits = []
    for _ in range(rounds):
        for a, b, c, d in groups():
            for word, off in ((a, "A"), (b, "B"), (c, "C"), (d, "D")):
                w = rds.block(word, off)
                bits += [(w >> i) & 1 for i in range(25, -1, -1)]
    return bits


def rds_wave(bits, rate, seconds, start_bit=0.37, clock_ppm=0.0):
    """The 57 kHz subcarrier: differential coding, biphase symbols, DSB. clock_ppm skews the station's clock."""
    e, prev = [], 0
    for b in bits:
        prev ^= b
        e.append(prev)
    e = np.array(e, dtype=np.float32) * 2 - 1
    t = np.arange(int(seconds * rate)) / rate * (1 + clock_ppm * 1e-6)
    pos = t * 1187.5 + start_bit
    k = np.minimum(pos.astype(int), len(e) - 1)
    first = (pos - np.floor(pos)) < 0.5
    m = np.where(first, e[k], -e[k])
    return (m * np.cos(2 * np.pi * 57_000 * t)).astype(np.float32)


def composite(rate, seconds, rds_level=0.04, noise=0.01, clock_ppm=0.0, seed=1):
    t = np.arange(int(seconds * rate)) / rate
    rng = np.random.default_rng(seed)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 3_100 * t)
    stereo = 0.2 * np.sin(2 * np.pi * 1_000 * t) * np.cos(2 * np.pi * 38_000 * t)
    pilot = 0.09 * np.cos(2 * np.pi * 19_000 * t)
    bits = bitstream(rounds=int(seconds * 1187.5 / (104 * 10)) + 2)
    return (audio + stereo + pilot + rds_level * rds_wave(bits, rate, seconds, clock_ppm=clock_ppm)
            + noise * rng.standard_normal(len(t))).astype(np.float32)


def run(dec, x, block):
    for i in range(0, len(x), block):
        dec.feed(x[i:i + block])


class CheckwordTests(unittest.TestCase):
    def test_a_block_s_syndrome_is_its_offset_word(self):
        for off, word in rds.OFFSET_WORD.items():
            self.assertEqual(rds.syndrome(rds.block(0xBEEF, off)), word)

    def test_one_flipped_bit_is_caught(self):
        w = rds.block(0x1234, "A")
        for i in range(26):
            self.assertNotIn(rds.syndrome(w ^ (1 << i)), rds.OFFSETS)


class DecoderTests(unittest.TestCase):
    def test_name_and_text_from_the_composite_signal(self):
        dec = rds.RdsDecoder()
        run(dec, composite(240_000, 4.0), 8160)
        self.assertEqual(dec.ps, "KTST FM")
        self.assertEqual(dec.rt, "Testing the RDS decoder")
        self.assertEqual(dec.pi, 0x1234)
        self.assertEqual(dec.pty_name, "Country")

    def test_station_clock_off_and_odd_block_sizes(self):
        dec = rds.RdsDecoder()
        run(dec, composite(240_000, 4.0, clock_ppm=40, seed=3), 7001)
        self.assertEqual(dec.ps, "KTST FM")

    def test_nothing_from_a_station_without_rds(self):
        dec = rds.RdsDecoder()
        run(dec, composite(240_000, 3.0, rds_level=0.0), 8160)
        self.assertEqual((dec.ps, dec.rt), ("", ""))

    def test_reset_forgets_the_station(self):
        dec = rds.RdsDecoder()
        run(dec, composite(240_000, 3.0), 8160)
        self.assertTrue(dec.ps)
        dec.reset()
        self.assertEqual((dec.ps, dec.rt, dec.pi), ("", "", None))

    def test_through_the_fm_receiver(self):
        rate, secs = demod.IN_RATE, 3.0
        mpx = composite(rate, secs, noise=0.0)
        phase = np.cumsum(2 * np.pi * demod.DEVIATION * mpx.astype(np.float64) / rate)
        rng = np.random.default_rng(5)
        iq = (np.exp(1j * phase) + 0.05 * (rng.standard_normal(len(phase)) + 1j * rng.standard_normal(len(phase))))
        iq = iq.astype(np.complex64)
        fm = demod.WFM()
        fm.rds = rds.RdsDecoder()
        t0 = time.perf_counter()
        block = 65_280
        for i in range(0, len(iq), block):
            fm.process(iq[i:i + block])
        took = time.perf_counter() - t0
        self.assertEqual(fm.rds.ps, "KTST FM")
        print("\n  FM + RDS: %.2f s of radio in %.2f s" % (secs, took))


if __name__ == "__main__":
    unittest.main()
