"""The wide view (ham and shortwave bands shown whole), auto tune (to the strongest signal in view) and the shortwave
bands and their menu."""
import os
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import demod  # noqa: E402
import receiver  # noqa: E402
import sdr_main  # noqa: E402
from test_audio import MemSink, wait_for, audio as audio_mod  # noqa: E402
from test_demod import tone_level  # noqa: E402
from test_ui import run_app, state  # noqa: E402
from test_wx import quantize  # noqa: E402


class FakeWideDongle:
    """A signal at one absolute frequency (sig_hz), wherever the dongle is tuned and at whatever rate."""

    def __init__(self, sig_hz):
        self.sig, self.tuner, self.serial, self.hf_direct = sig_hz, "R828D", "1", False
        self.freq = self.rate = None
        self.freqs, self.rates, self.n = [], [], 0

    def set_sample_rate(self, hz):
        self.rate = int(hz)
        self.rates.append(self.rate)

    def set_center_freq(self, hz):
        self.freq = int(hz)
        self.freqs.append(self.freq)

    def reset_buffer(self): pass
    def set_gain_auto(self): pass
    def set_gain_db(self, db): pass
    def close(self): pass

    def read(self, nbytes):
        n = nbytes // 2
        t = (self.n + np.arange(n)) / self.rate
        self.n += n
        time.sleep(0.01)
        return quantize(0.2 * np.exp(2j * np.pi * (self.sig - self.freq) * t))


class WideCenterTests(unittest.TestCase):
    R = receiver.RATE

    def test_a_band_that_fits_is_shown_whole_from_its_middle(self):
        self.assertEqual(receiver.wide_center(14_200_000, (14_000_000, 14_350_000), self.R), 14_175_000)
        self.assertEqual(receiver.wide_center(14_349_000, (14_000_000, 14_350_000), self.R), 14_175_000)
        # a station on the middle would sit on the dongle's DC spike: the dongle moves off it
        c = receiver.wide_center(14_175_000, (14_000_000, 14_350_000), self.R)
        self.assertGreaterEqual(abs(c - 14_175_000), receiver.WIDE_GUARD)

    def test_a_wider_band_follows_the_station_but_only_when_it_leaves_the_view(self):
        view = (420_000_000, 450_000_000)                                 # 70 cm: 30 MHz, more than one view
        c = receiver.wide_center(446_000_000, view, self.R)
        self.assertEqual(c, 446_030_000)
        self.assertEqual(receiver.wide_center(446_500_000, view, self.R, c), c)          # still in view: stays
        c2 = receiver.wide_center(447_000_000, view, self.R, c)                          # out of view: follows
        self.assertEqual(c2, 447_030_000)


class WideReceiverTests(unittest.TestCase):
    def test_usb_in_the_wide_view_plays_the_station_and_keeps_the_dongle_still(self):
        dev = FakeWideDongle(14_201_000)                                  # USB dial 14.200: a 1 kHz tone
        sink = MemSink()
        rx = receiver.Receiver(rate=demod.IN_RATE, row_hz=20, device_factory=lambda: dev,
                               audio=audio_mod.AudioOut(sink_factory=lambda: sink))
        rx.volume = 1.0
        rx.set_mode("usb", 14_200_000, view=(14_000_000, 14_350_000))
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 72000, 15.0))
            self.assertGreater(tone_level(sink.samples()[24000:], 1000.0), 0.3)
            self.assertEqual(dev.rates, [demod.IN_RATE])                  # the whole 1.92 MHz picture
            self.assertEqual(dev.freqs, [14_175_000])                     # the middle of 20 m
            self.assertTrue(wait_for(lambda: rx.row_rate == demod.IN_RATE, 4.0))
            dev.sig = 14_301_000                                          # tune across the band: no retune
            rx.set_freq(14_300_000)
            n0 = len(sink.samples())
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n0 + 72000, 15.0))
            self.assertGreater(tone_level(sink.samples()[n0 + 24000:], 1000.0), 0.3)
            self.assertEqual(dev.freqs, [14_175_000])
            rx.set_mode("usb", 14_200_000, view=None)                     # the narrow view again: 240 ksps
            self.assertTrue(wait_for(lambda: dev.rates[-1] == 240_000 and dev.freqs[-1] == 14_230_000, 6.0))
        finally:
            rx.stop()

    def test_set_mode_without_a_view_keeps_the_view(self):
        rx = receiver.Receiver(device_factory=lambda: None)
        rx.set_mode("usb", 7_200_000, view=(7_000_000, 7_300_000))
        rx.set_mode("lsb")
        self.assertEqual(rx.want()["view"], (7_000_000, 7_300_000))
        rx.set_mode("fm", 100_000_000, view=None)
        self.assertIsNone(rx.want()["view"])


class AutoTuneTests(unittest.TestCase):
    def row(self, n=1024, center=10_000_000, rate=1_920_000, peaks=()):
        r = np.full(n, -90.0)
        r[n // 2] = -20.0                                                 # the DC spike, strongest of all
        for f, db in peaks:
            i = int(round((f - center) / (rate / n))) + n // 2
            r[i] = db
        return r

    def test_finds_the_strongest_signal_but_never_the_dc_spike(self):
        r = self.row(peaks=[(10_300_000, -50.0), (9_700_000, -40.0)])
        f, lvl = sdr_main.find_strongest(r, 10_000_000, 1_920_000, 9_000_000, 11_000_000)
        self.assertAlmostEqual(f, 9_700_000, delta=1_000)
        self.assertGreater(lvl, 40)

    def test_stays_inside_the_band(self):
        r = self.row(peaks=[(10_300_000, -50.0), (9_700_000, -40.0)])
        f, _ = sdr_main.find_strongest(r, 10_000_000, 1_920_000, 10_100_000, 11_000_000)
        self.assertAlmostEqual(f, 10_300_000, delta=1_000)

    def test_nothing_above_the_noise_means_no_signal(self):
        _, lvl = sdr_main.find_strongest(self.row(), 10_000_000, 1_920_000, 9_000_000, 11_000_000)
        self.assertLess(lvl, sdr_main.AUTO_MIN_DB)

    def test_where_each_mode_tunes_for_a_peak(self):
        self.assertEqual(sdr_main.auto_target(101_143_000, "fm"), 101_100_000)
        self.assertEqual(sdr_main.auto_target(14_201_040, "usb"), 14_200_000)
        self.assertEqual(sdr_main.auto_target(7_199_020, "lsb"), 7_200_000)
        self.assertEqual(sdr_main.auto_target(9_580_040, "am"), 9_580_000)


class ShortwaveTableTests(unittest.TestCase):
    def test_the_shortwave_bands(self):
        self.assertEqual(len(sdr_main.SW_BANDS), 15)
        for k, lab, lo, hi, f, m, s in sdr_main.SW_BANDS:
            self.assertTrue(lo < f < hi, k)
            self.assertEqual(sdr_main.group_of(k), "sw")
            vlo, vhi = sdr_main.rx_view(k)
            self.assertTrue(vlo < lo and vhi > hi, k)                     # shown a little past both edges
        b = sdr_main.BANDS
        self.assertEqual((b["sw31"]["lo"], b["sw31"]["hi"]), (9_400_000, 9_900_000))
        self.assertEqual((b["swall"]["lo"], b["swall"]["hi"]), (1_700_000, 30_000_000))
        self.assertEqual(b["sw49"]["modes"], ("am", "usb", "lsb"))
        self.assertEqual(sdr_main.rx_view("ham20"), (13_965_000, 14_385_000))
        self.assertIsNone(sdr_main.rx_view("cb"))

    def test_every_band_tunes_a_little_past_its_edges(self):
        self.assertEqual(sdr_main.limits("ham60"), (5_305_500, 5_431_500))      # at least 25 kHz
        self.assertEqual(sdr_main.limits("cb"), (26_915_000, 27_455_000))       # 10 % of 450 kHz
        self.assertEqual(sdr_main.limits("ham2"), (143_600_000, 148_400_000))
        self.assertEqual(sdr_main.limits("wx"), (162_375_000, 162_600_000))     # none: its view ends there
        self.assertEqual(sdr_main.snap(14_380_000, "ham20"), 14_380_000)
        self.assertEqual(sdr_main.snap(14_500_000, "ham20"), 14_385_000)
        for k in sdr_main.BANDS:
            lo, hi = sdr_main.limits(k)
            self.assertTrue(sdr_main.FMIN <= lo <= sdr_main.BANDS[k]["lo"] <= sdr_main.BANDS[k]["hi"] <= hi <= sdr_main.FMAX,
                            k)                                       # APRS is one frequency: lo == hi
            if k != "wx":                                            # weather has no margin; the others do
                self.assertTrue(lo < sdr_main.BANDS[k]["lo"] and sdr_main.BANDS[k]["hi"] < hi, k)
        self.assertIsNone(sdr_main.rx_view("am"))

    def test_saved_shortwave_band_is_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            self.assertEqual(sdr_main.load_state(p)["sw"], "sw31")
            import json
            with open(p, "w") as f:
                json.dump({"band": "sw19", "freq": 15_400_000, "sw": "ham20"}, f)
            st = sdr_main.load_state(p)
            self.assertEqual((st["band"], st["sw"], st["ham"]), ("sw19", "sw19", "ham20"))
            with open(p, "w") as f:
                json.dump({"sw": "ham20"}, f)
            self.assertEqual(sdr_main.load_state(p)["sw"], "sw31")


SW_BTN, HAM_BTN, SW31, CLOSE = "click:1015:46", "click:1183:46", "click:975:187", "click:1138:128"


class ShortwaveUiTests(unittest.TestCase):
    def test_sw_button_opens_its_menu_and_a_band_button_tunes_there(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s" % (SW_BTN, SW31), d, seconds=7)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("sw menu open", r.stdout)
            st = state(d)
            self.assertEqual((st["band"], st["freq"], st["modes"]["sw31"], st["sw"]), ("sw31", 9_600_000, "am", "sw31"))

    def test_ham_button_while_the_sw_menu_is_open_switches_menus(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s %s" % (SW_BTN, HAM_BTN, CLOSE), d, seconds=7)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("sw menu closed", r.stdout)
            self.assertIn("ham menu open", r.stdout)
            self.assertIn("ham menu closed", r.stdout)
            self.assertEqual(state(d)["band"], "fm")

    def test_t_key_auto_tunes_to_the_simulated_station(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("left left t", d, seconds=8)                     # 99.8 MHz, station there; auto tune
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("auto tune start", r.stdout)
            self.assertIn("auto tune: peak", r.stdout)
            self.assertEqual(state(d)["band"], "fm")


if __name__ == "__main__":
    unittest.main()
