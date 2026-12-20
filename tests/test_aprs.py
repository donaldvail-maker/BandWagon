"""APRS: packets built here the way radios send them come back out with the right station, position and weather,
also with noise, unequal tones and a sender whose clock is 1 % off; noise alone gives nothing."""
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
import aprs  # noqa: E402

RATE = 48_000


def tx(frames, noise=0.05, seed=0, baud=1200, twist=1.0):
    rng = np.random.default_rng(seed)
    parts = [np.zeros(RATE // 2)]
    for f in frames:
        a = aprs.afsk(f, baud=baud)
        if twist != 1.0:                                   # the 2200 Hz tone louder or quieter than 1200 Hz
            spec = np.fft.rfft(a)
            fr = np.fft.rfftfreq(len(a), 1 / RATE)
            spec *= np.interp(fr, [1200, 2200], [1.0, twist])
            a = np.fft.irfft(spec, len(a)).astype(np.float32)
        parts += [0.4 * a, np.zeros(RATE // 3)]
    x = np.concatenate(parts)
    return (x + noise * rng.standard_normal(len(x))).astype(np.float32)


def run(x, block=1632, log=None):
    a = aprs.Aprs(log)
    for i in range(0, len(x), block):
        a.feed(x[i:i + block])
    return a


POS = aprs.ax25_frame("N0CALL-9", "APRS", ["WIDE1-1", "WIDE2-1"], "!4903.50N/07201.75W>Driving to the store")
WX = aprs.ax25_frame("KD0WX", "APRS", ["WIDE2-1"], "@092345z4903.50N/07201.75W_220/004g005t077r000h50b09900")
COMP = aprs.ax25_frame("W1AW", "APRS", [], "=/5L!!<*e7>7P[Home station")
MSG = aprs.ax25_frame("KC1ABC", "APRS", [], ":N0CALL-9 :Hello there{01")


class FrameTests(unittest.TestCase):
    def test_crc_and_addresses(self):
        self.assertEqual(aprs.crc_x25(b"123456789"), 0x906E)
        src, dest, path, info = aprs.parse_ax25(POS[:-2])
        self.assertEqual((src, dest, path), ("N0CALL-9", "APRS", ["WIDE1-1", "WIDE2-1"]))
        self.assertTrue(info.startswith("!4903.50N"))

    def test_plain_position(self):
        p = aprs.parse(*aprs.parse_ax25(POS[:-2]))
        self.assertAlmostEqual(p["lat"], 49.058333, places=4)
        self.assertAlmostEqual(p["lon"], -72.029167, places=4)
        self.assertEqual((p["symbol"], aprs.describe(p["symbol"]), p["comment"]), ("/>", "car",
                                                                                   "Driving to the store"))

    def test_weather_station(self):
        p = aprs.parse(*aprs.parse_ax25(WX[:-2]))
        self.assertEqual(p["kind"], "weather")
        self.assertEqual(p["wx"], {"wind_dir": 220, "wind_mph": 4, "gust_mph": 5, "temp_f": 77, "rain_1h": 0,
                                   "humidity": 50, "pressure": 990.0})

    def test_compressed_position(self):
        p = aprs.parse(*aprs.parse_ax25(COMP[:-2]))
        self.assertAlmostEqual(p["lat"], 49.5, places=2)
        self.assertAlmostEqual(p["lon"], -72.75, places=2)
        self.assertEqual(p["symbol"], "/>")

    def test_mic_e(self):
        # 33 deg 25.64 N, 112 deg 07.74 W: destination digits 3 3 2 5 6 4, with north (4th), +100 degrees (5th)
        # and west (6th) flagged by letters P-Y
        info = "`" + chr(112 - 100 + 28) + chr(7 + 28) + chr(74 + 28) + chr(28) + chr(28) + chr(28) + ">/" + \
            "Mobile"
        p = aprs.parse("K7ABC-9", "S32UVT", [], info)
        self.assertEqual(p["kind"], "position")
        self.assertAlmostEqual(p["lat"], 33 + 25.64 / 60, places=4)
        self.assertAlmostEqual(p["lon"], -(112 + 7.74 / 60), places=4)
        self.assertEqual(p["symbol"], "/>")

    def test_message(self):
        p = aprs.parse(*aprs.parse_ax25(MSG[:-2]))
        self.assertEqual(p["kind"], "message")
        self.assertEqual(p["text"], "to N0CALL-9: Hello there{01")


class RadioTests(unittest.TestCase):
    def test_packets_through_the_tones(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "aprs.log")
            a = run(tx([POS, WX, COMP, MSG]), log=log)
            self.assertEqual(set(a.stations), {"N0CALL-9", "KD0WX", "W1AW", "KC1ABC"})
            self.assertEqual(a.packets, 4)
            self.assertEqual(a.stations["KD0WX"]["wx"]["temp_f"], 77)
            with open(log) as f:
                self.assertEqual(len(f.readlines()), 4)

    def test_noisy_unequal_tones_and_a_fast_clock(self):
        a = run(tx([POS, WX] * 2, noise=0.12, seed=3, baud=1212, twist=0.5))
        self.assertIn("N0CALL-9", a.stations)
        self.assertIn("KD0WX", a.stations)
        a = run(tx([POS], noise=0.12, seed=4, baud=1188, twist=2.0))
        self.assertIn("N0CALL-9", a.stations)

    def test_a_station_heard_again_is_counted(self):
        a = run(tx([POS, POS, POS]))
        self.assertEqual(a.stations["N0CALL-9"]["count"], 3)

    def test_nothing_from_noise(self):
        a = run((np.random.default_rng(9).standard_normal(RATE * 6) * 0.3).astype(np.float32))
        self.assertEqual(a.stations, {})


if __name__ == "__main__":
    unittest.main()
