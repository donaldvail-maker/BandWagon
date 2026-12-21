"""CB with SSB, the emergency channels (only the channels, each in its own mode), and tuning on from one ham or
shortwave band into the next."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import sdr_main as m  # noqa: E402
from test_ui import run_app, state  # noqa: E402

EMRG_BTN = "click:1135:75"
CH = {n: f for n, f, _ in m.EMERG_CHANNELS}


class CbTests(unittest.TestCase):
    def test_cb_has_ssb(self):
        self.assertEqual(m.BANDS["cb"]["modes"], ("am", "cbfm", "usb", "lsb"))
        st = m.load_state("/nonexistent")
        st["band"], st["modes"]["cb"] = "cb", "usb"
        self.assertEqual(m.rx_mode(st), "usb")


class EmergTests(unittest.TestCase):
    def test_fine_tuning_around_a_channel_then_on_to_the_next(self):
        f = CH["MARINE 16"]
        self.assertEqual(m.snap(f + 1000, "emerg", 1000), f + 1000)             # free tuning near the channel
        self.assertEqual(m.snap(f - 12500, "emerg", -12500), f - 12500)
        self.assertEqual(m.snap(f + 26000, "emerg", 1000), CH["MILITARY"])     # past its 25 kHz: the next channel
        self.assertEqual(m.snap(f - 26000, "emerg", -1000), CH["VCALL10"])
        self.assertEqual(m.snap(CH["8CALL90"] + 30000, "emerg", 5000), CH["8CALL90"] + 25000)   # the last one's end
        self.assertEqual(m.snap(CH["CB 9"] - 30000, "emerg", -5000), CH["CB 9"] - 25000)

    def test_typed_frequency_lands_on_its_channel(self):
        self.assertEqual(m.snap(121_500_000, "emerg", 121_500_000 - CH["MARINE 16"]), CH["AIRCRAFT"])
        self.assertEqual(m.parse_typed("2", "emerg"), CH["AIRCRAFT"])
        self.assertEqual(m.snap(160_000_000, "emerg"), CH["MARINE 16"])        # nearest when no direction

    def test_each_channel_its_own_mode(self):
        st = m.load_state("/nonexistent")
        st["band"] = "emerg"
        for name, f, mode in m.EMERG_CHANNELS:
            st["freq"] = f
            self.assertEqual(m.rx_mode(st), mode, name)
        self.assertEqual(m.rx_mode(dict(st, freq=CH["AIRCRAFT"])), "am")

    def test_scan_goes_through_the_channels(self):
        self.assertEqual(m.scan_list("emerg", 25000, "nfm"), sorted(m.EMERG_FREQS))

    def test_readout_names_the_channel(self):
        self.assertEqual(m.readout_text(CH["MARINE 16"], "emerg"), "MARINE 16  156.8000 MHz")

    def test_button_and_arrow(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s right" % EMRG_BTN, d)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual(st["band"], "emerg")
            self.assertEqual(st["freq"], CH["MARINE 16"] + 5000)               # one 5 kHz step from MARINE 16


class ChainTests(unittest.TestCase):
    def test_on_into_the_next_ham_band(self):
        lo, hi = m.limits("ham20")
        self.assertEqual(m.group_next("ham20", hi + 1000, hi), ("ham17", m.limits("ham17")[0]))
        self.assertEqual(m.group_next("ham20", lo - 1000, lo), ("ham30", m.limits("ham30")[1]))

    def test_stops_at_the_end_first(self):
        lo, hi = m.limits("ham20")
        self.assertIsNone(m.group_next("ham20", hi + 500, hi - 500))           # this step ends at the edge
        self.assertIsNone(m.group_next("ham20", 14_200_000, 14_199_000))

    def test_ends_of_the_group(self):
        lo, hi = m.limits("ham160")
        self.assertIsNone(m.group_next("ham160", lo - 1000, lo))
        lo, hi = m.limits("ham23")
        self.assertIsNone(m.group_next("ham23", hi + 1000, hi))
        self.assertIsNone(m.group_next("swall", 31_000_000, 30_000_000))

    def test_typed_frequency_in_another_band(self):
        self.assertEqual(m.group_next("ham20", 7_200_000, 14_200_000), ("ham40", 7_200_000))
        self.assertEqual(m.group_next("sw31", 6_000_000, 9_600_000), ("sw49", 6_000_000))

    def test_shortwave_chain(self):
        lo, hi = m.limits("sw31")
        self.assertEqual(m.group_next("sw31", hi + 5000, hi), ("sw25", m.limits("sw25")[0]))

    def test_right_arrow_at_the_top_of_20m(self):
        lo, hi = m.limits("ham20")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                json.dump({"band": "ham20", "freq": hi, "step": 1000}, f)
            r = run_app("right", d)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["band"], st["freq"]), ("ham17", m.limits("ham17")[0]))
            self.assertEqual(st["ham"], "ham17")                               # the HAM button comes back here


if __name__ == "__main__":
    unittest.main()
