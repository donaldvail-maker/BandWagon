"""The scanner: stepping, stopping on a signal, confirming, moving on after the hang time, the DC spike, and the Scan
button in the real app (simulated dongle)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import scanner  # noqa: E402
import sdr_main  # noqa: E402
from test_ui import run_app, state  # noqa: E402

N, RATE = 1024, 240_000
SCAN_BTN = "click:1043:302"


def row(center, rate=RATE, signals=(), seed=0, width=3000, db=-30.0, skirt=None):
    """A spectrum row like the receiver's (each the average of 8 FFTs): noise near -60 dB, plus db within width of
    each signal frequency, and optionally a skirt (db, out to Hz) around it."""
    rs = np.random.RandomState(seed)
    r = -60.0 + 10 * np.log10(rs.exponential(1.0, (8, N)).mean(axis=0))
    f = center + (np.arange(N) - N // 2) * (rate / N)
    for s in signals:
        if skirt:
            r[np.abs(f - s) <= skirt[1]] = skirt[0]
        r[np.abs(f - s) <= width] = db
    return r


def offset_where(f, c):
    return f + 30_000


class ScannerTests(unittest.TestCase):
    def drive(self, sc, signals, rows=60, t0=0.0, dt=0.03):
        """Feed rows as the app would (the dongle where the scanner wants it); returns the actions."""
        acts, t = [], t0
        for k in range(rows):
            c = sc.where(sc.freq, None)
            a = sc.feed(c, RATE, row(c, signals=signals, seed=k), t)
            if a:
                acts.append(a)
            t += dt
        return acts

    def test_steps_over_quiet_channels_and_stops_on_a_busy_one(self):
        sc = scanner.Scanner([1_000_000, 1_010_000, 1_020_000, 1_030_000], 1_000_000, offset_where, 4000)
        self.assertEqual(sc.freq, 1_010_000)                                  # starts after the tuned one
        acts = self.drive(sc, [1_030_000], rows=20)
        holds = [a for a in acts if a[0] == "hold"]
        self.assertEqual(len(holds), 1, acts)
        self.assertEqual(holds[0][1], 1_030_000)
        self.assertGreater(holds[0][2], 20)
        self.assertTrue(sc.held)

    def test_stays_while_the_signal_lasts_then_moves_on_after_the_hang_time(self):
        sc = scanner.Scanner([1_000_000, 1_010_000], 1_000_000, offset_where, 4000)
        self.drive(sc, [1_010_000], rows=10)
        self.assertTrue(sc.held)
        self.assertEqual(self.drive(sc, [1_010_000], rows=100, t0=10.0), [])   # still on the air: stays
        acts = self.drive(sc, [], rows=40, t0=20.0, dt=0.1)                     # gone: 2 s later it moves on
        self.assertEqual(acts[0], ("resume", 1_000_000))
        self.assertFalse(sc.held)

    def test_one_noisy_row_does_not_stop_it(self):
        sc = scanner.Scanner([1_000_000, 1_010_000, 1_020_000], 1_000_000, offset_where, 4000)
        c = sc.where(sc.freq, None)
        sc.feed(c, RATE, row(c), 0)                                           # settles
        sc.feed(c, RATE, row(c, signals=[1_010_000]), 0.03)                    # one row busy ...
        for k in range(30):                                                    # ... then nothing
            c = sc.where(sc.freq, None)
            self.assertNotEqual((sc.feed(c, RATE, row(c, seed=k + 1), 0.06 + k * 0.03) or ("",))[0], "hold")
        self.assertFalse(sc.held)

    def test_rows_from_before_a_retune_are_ignored(self):
        sc = scanner.Scanner([1_000_000, 1_010_000], 1_000_000, offset_where, 4000)
        for k in range(10):                                                    # the dongle is still elsewhere
            self.assertIsNone(sc.feed(5_000_000, RATE, row(5_000_000, signals=[1_010_000]), k))
        self.assertFalse(sc.held)

    def test_wide_view_checks_many_frequencies_from_one_row(self):
        freqs = list(range(14_000_000, 14_350_001, 1000))
        sc = scanner.Scanner(freqs, 14_000_000, lambda f, c: 14_175_000, 1500, offset=1500)
        acts, k = [], 0
        while not sc.held and k < 10:
            a = sc.feed(14_175_000, 1_920_000, row(14_175_000, 1_920_000, signals=[14_230_000], seed=k), k * 0.03)
            acts.append(a)
            k += 1
        self.assertTrue(sc.held)
        self.assertLessEqual(k, 1 + scanner.CONFIRM_ROWS)                      # a 230 kHz sweep in a handful of rows
        self.assertTrue(14_225_000 <= sc.freq <= 14_230_000, sc.freq)

    def test_the_dc_spike_is_not_a_station(self):
        lv = scanner.level_db(row(100_000_000, signals=[100_000_000]), 100_000_000, RATE, 100_000_000, 2000)
        self.assertIsNone(lv)                                                 # only the spike: left out
        lv = scanner.level_db(row(100_000_000, signals=[100_000_000]), 100_000_000, RATE, 100_000_000, 8000)
        self.assertLess(lv, 10)                                               # the spike is not counted in a window

    def test_pure_noise_does_not_look_busy(self):
        busy = 0
        for k in range(50):
            lv = scanner.RowLevels(row(14_175_000, 1_920_000, seed=k), 14_175_000, 1_920_000)
            busy += sum(lv.peak(f, 5000) >= scanner.STOP_DB for f in range(14_000_000, 14_160_000, 1000))
        self.assertEqual(busy, 0)                                             # of 8000 single-row checks

    def test_a_narrow_weak_signal_in_a_wide_window_is_found(self):
        sc = scanner.Scanner(list(range(88_100_000, 90_000_000, 100_000)), 88_100_000, lambda f, c: f, 60_000,
                             stop_db=6.0)
        acts = self.drive_rate(sc, dict(signals=[88_520_000], width=2000, db=-50.0), 1_920_000)
        self.assertIn(("hold", 88_500_000), [a[:2] for a in acts], acts)           # +10 dB, 4 kHz wide

    def test_a_signal_spilling_into_the_next_channel_stops_on_its_own_channel(self):
        ch = [462_550_000 + 12_500 * k for k in range(8)]
        spill = dict(signals=[462_575_000], skirt=(-42.0, 9000))                 # reaches into 462.5625's window
        sc = scanner.Scanner(ch, 462_550_000, offset_where, 5000)
        acts = self.drive_rate(sc, spill, RATE)
        self.assertEqual([a[1] for a in acts if a[0] == "hold"], [462_575_000], acts)
        sc = scanner.Scanner(ch, 462_575_000, offset_where, 5000)                  # started again from there: it
        acts = self.drive_rate(sc, spill, RATE, rows=10)                            # goes on past it (and stops
        self.assertEqual([a for a in acts if a[0] == "hold"], [], acts)            # again only a lap later)
        self.assertGreater(sc.freq, 462_600_000)

    def drive_rate(self, sc, sig, rate, rows=60):
        acts = []
        for k in range(rows):
            c = sc.where(sc.freq, None)
            a = sc.feed(c, rate, row(c, rate, seed=k, **sig), k * 0.03)
            if a:
                acts.append(a)
            if sc.held:
                break
        return acts
        lv = scanner.level_db(row(100_000_000, signals=[100_020_000]), 100_000_000, RATE, 100_020_000, 4000)
        self.assertGreater(lv, 20)


class ScanListTests(unittest.TestCase):
    def test_channel_bands_scan_their_channels(self):
        self.assertEqual(sdr_main.scan_list("murs", 10000, "nfm"), sdr_main.MURS_CHANNELS)
        self.assertEqual(len(sdr_main.scan_list("gmrs", 12500, "nfm")), 30)          # 22 + repeater inputs
        self.assertEqual(len(sdr_main.scan_list("cb", 10000, "am")), 40)
        self.assertEqual(sdr_main.scan_list("wx", 1000, "wx"), sdr_main.WX_CHANNELS)

    def test_other_bands_scan_by_the_step_but_not_finer_than_the_mode_needs(self):
        for step in (1000, 100_000, 1_000_000):                                    # FM: the US station grid,
            fm = sdr_main.scan_list("fm", step, "fm")                               # whatever the step
            self.assertEqual((fm[0], fm[-1], fm[1] - fm[0]), (72_900_000, 111_100_000, 200_000))
            self.assertIn(88_100_000, fm)
            self.assertIn(107_900_000, fm)
            self.assertTrue(all(f % 200_000 == 100_000 for f in fm))
        h = sdr_main.scan_list("ham20", 1, "usb")
        self.assertEqual(h[1] - h[0], 1000)
        self.assertEqual(sdr_main.scan_list("ham20", 5000, "usb")[1] - h[0], 5000)


class ScanButtonTests(unittest.TestCase):
    def test_scan_on_weather_stops_on_the_first_station(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                json.dump({"band": "wx", "freq": 162_400_000}, f)
            r = run_app(SCAN_BTN, d, seconds=9)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("scan start band wx freqs 7 from 162425000", r.stdout)
            self.assertIn("scan hold 162450000", r.stdout)                    # WX3, the simulator's station
            self.assertNotIn("scan stop", r.stdout)
            self.assertEqual(state(d)["freq"], 162_450_000)

    def test_s_starts_and_stops_and_tuning_by_hand_stops_it(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("s s", d, seconds=6)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("scan start band fm", r.stdout)
            self.assertIn("scan stop", r.stdout)
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                json.dump({"band": "murs", "freq": 154_600_000}, f)
            r = run_app("s left", d, seconds=6)
            self.assertIn("scan start band murs freqs 5 from 151820000", r.stdout)   # wraps round to channel 1
            self.assertIn("scan stop", r.stdout)


if __name__ == "__main__":
    unittest.main()
