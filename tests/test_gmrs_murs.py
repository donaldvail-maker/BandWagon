"""FRS / GMRS and MURS: channel tables, readout, channel typing, labels, and the buttons in the real app."""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import receiver  # noqa: E402
import sdr_main  # noqa: E402
from test_ui import run_app, state  # noqa: E402

GMRS_BTN, MURS_BTN = "click:1099:75", "click:1183:75"


class ChannelTableTests(unittest.TestCase):
    def test_the_22_frs_gmrs_channels_and_the_repeater_inputs(self):
        ch = sdr_main.GMRS_CHANNELS
        self.assertEqual(len(set(ch)), 22)
        self.assertEqual((ch[0], ch[6], ch[7], ch[13], ch[14], ch[21]),
                         (462_562_500, 462_712_500, 467_562_500, 467_712_500, 462_550_000, 462_725_000))
        self.assertEqual(sdr_main.GMRS_INPUTS, [467_550_000 + 25_000 * i for i in range(8)])
        self.assertTrue(all(ch[14 + i] + 5_000_000 == sdr_main.GMRS_INPUTS[i] for i in range(8)))   # +5 MHz
        b = sdr_main.BANDS["gmrs"]
        self.assertTrue(all(b["lo"] <= f <= b["hi"] for f in ch + sdr_main.GMRS_INPUTS))
        self.assertEqual(b["mode"], "nfm")

    def test_the_5_murs_channels(self):
        self.assertEqual(sdr_main.MURS_CHANNELS, [151_820_000, 151_880_000, 151_940_000, 154_570_000, 154_600_000])
        b = sdr_main.BANDS["murs"]
        self.assertTrue(all(b["lo"] <= f <= b["hi"] for f in sdr_main.MURS_CHANNELS))
        self.assertTrue(all(f % b["step"] == 0 for f in sdr_main.MURS_CHANNELS))
        self.assertTrue(all(f % sdr_main.BANDS["gmrs"]["step"] == 0 for f in sdr_main.GMRS_CHANNELS))

    def test_readout_and_channel_typing(self):
        r = sdr_main.readout_text
        self.assertEqual(r(462_662_500, "gmrs"), "CH5  462.6625 MHz")
        self.assertEqual(r(467_550_000, "gmrs"), "CH15R  467.5500 MHz")
        self.assertEqual(r(462_663_000, "gmrs"), "462.663000 MHz")
        self.assertEqual(r(154_600_000, "murs"), "CH5  154.600 MHz")
        self.assertEqual(r(27_185_000, "cb"), "CH19  27.185 MHz")                   # unchanged
        p = sdr_main.parse_typed
        self.assertEqual(p("20", "gmrs"), 462_675_000)
        self.assertEqual(p("8", "gmrs"), 467_562_500)
        self.assertEqual(p("462.6", "gmrs"), 462_600_000)
        self.assertEqual(p("4", "murs"), 154_570_000)
        self.assertEqual(p("151.94", "murs"), 151_940_000)

    def test_labels_and_tuning_a_little_past_the_edges(self):
        names = [n for n, _ in sdr_main.channel_labels("gmrs")]
        self.assertEqual(len(names), 30)
        self.assertIn("22R", names)
        self.assertEqual([n for n, _ in sdr_main.channel_labels("murs")], ["1", "2", "3", "4", "5"])
        lo, hi = sdr_main.limits("murs")
        self.assertTrue(lo < 151_820_000 and hi > 154_600_000)
        self.assertEqual(sdr_main.rx_mode(sdr_main.load_state("/nonexistent/x"), "gmrs"), "nfm")
        self.assertIsNone(sdr_main.rx_view("gmrs"))                                 # the narrow view: labels fit
        self.assertEqual(receiver.center_for("nfm", 462_562_500), 462_592_500)


class ButtonTests(unittest.TestCase):
    def test_gmrs_button_and_channel_typing(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s f 1 7 RETURN" % GMRS_BTN, d, seconds=7)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["band"], st["freq"]), ("gmrs", 462_600_000))     # channel 17
            self.assertIn("band gmrs freq 462562500 mode nfm", r.stdout)

    def test_murs_tuning_jumps_the_empty_gap(self):
        self.assertEqual(sdr_main.snap(152_500_000, "murs", 1), 154_570_000)            # going up: channel 4
        self.assertEqual(sdr_main.snap(154_500_000, "murs", -1), 151_940_000)           # going down: channel 3
        self.assertEqual(sdr_main.snap(151_960_000, "murs", 1), 151_960_000)            # the margin is kept
        self.assertEqual(sdr_main.snap(152_000_000, "murs"), 151_940_000)               # nearer the low side
        self.assertEqual(sdr_main.segments("murs"), [(151_795_000, 151_965_000), (154_545_000, 154_625_000)])
        self.assertEqual(sdr_main.band_edges("murs"), [151_820_000, 151_940_000, 154_570_000, 154_600_000])
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                f.write('{"band": "murs", "freq": 151940000, "step": 10000}')
            r = run_app("right right right right", d, seconds=7)                        # .95 .96, then the jump
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual(state(d)["freq"], 154_580_000)                             # channel 4 + 10 kHz
            r = run_app("left left left left", d, seconds=7)                            # .57 .56 .55, then the jump
            self.assertEqual(state(d)["freq"], 151_940_000)                             # back over it: channel 3

    def test_murs_button_and_stepping_between_channels(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s right right right right right right" % MURS_BTN, d, seconds=8)   # 151.82 + 6 x 10 kHz
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual((state(d)["band"], state(d)["freq"]), ("murs", 151_880_000))


if __name__ == "__main__":
    unittest.main()
