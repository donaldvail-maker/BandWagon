import json
import os
import sys
import tempfile
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import sdr_main  # noqa: E402


class StateTests(unittest.TestCase):
    def test_defaults_when_missing_or_broken(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            st = sdr_main.load_state(p)
            self.assertEqual((st["band"], st["freq"], st["step"]), ("fm", 100_000_000, 100000))
            self.assertEqual(st["bands"]["am"], {"freq": 1_010_000, "step": 10000})
            with open(p, "w") as f:
                f.write("{not json")
            self.assertEqual(sdr_main.load_state(p)["step"], 100000)

    def test_roundtrip_and_clamping(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            st = sdr_main.load_state(p)
            st.update(freq=98_500_000, gain=None, step=25000)
            sdr_main.save_state(p, st)
            back = sdr_main.load_state(p)
            # gain None (the dongle's own automatic gain, from before) comes back as auto gain, starting at 20.7 dB
            self.assertEqual((back["freq"], back["gain"], back["agc"], back["step"]), (98_500_000, 20.7, True, 25000))
            with open(p, "w") as f:
                json.dump({"freq": 5_000_000_000, "step": 7, "evil": 1}, f)
            back = sdr_main.load_state(p)
            self.assertEqual(back["freq"], sdr_main.BANDS["fm"]["freq"])       # not in the band: back to its default
            self.assertEqual(back["step"], 100000)
            self.assertNotIn("evil", back)

    def test_old_state_file_without_bands_still_loads(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            with open(p, "w") as f:
                json.dump({"freq": 100100000, "gain": 20.7, "step": 100000, "volume": 0.5}, f)
            st = sdr_main.load_state(p)
            self.assertEqual((st["band"], st["freq"], st["volume"]), ("fm", 100_100_000, 0.5))

    def test_am_band_is_remembered_and_kept_in_range(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            with open(p, "w") as f:
                json.dump({"band": "am", "freq": 1_340_000, "step": 9000,
                           "bands": {"fm": {"freq": 93_300_000, "step": 200000}, "am": {"freq": 1, "step": 3}}}, f)
            st = sdr_main.load_state(p)
            self.assertEqual((st["band"], st["freq"], st["step"]), ("am", 1_340_000, 10000))     # AM step is fixed
            self.assertEqual(st["bands"]["fm"], {"freq": 93_300_000, "step": 200000})
            self.assertEqual(st["bands"]["am"], {"freq": 1_010_000, "step": 10000})   # nonsense replaced by defaults
            with open(p, "w") as f:
                json.dump({"band": "am", "freq": 100_000_000}, f)                      # FM frequency saved as AM
            self.assertEqual(sdr_main.load_state(p)["freq"], 1_010_000)
            with open(p, "w") as f:
                json.dump({"band": "shortwave"}, f)
            self.assertEqual(sdr_main.load_state(p)["band"], "fm")

    def test_gain_list_is_sorted_and_includes_default(self):
        self.assertEqual(sdr_main.GAINS, sorted(sdr_main.GAINS))
        self.assertIn(20.7, sdr_main.GAINS)

    def test_band_defaults_are_inside_their_bands_and_steps_are_listed(self):
        for b in sdr_main.BANDS.values():
            self.assertTrue(b["lo"] <= b["freq"] <= b["hi"])
            self.assertIn(b["step"], sdr_main.STEPS)

    def test_us_am_band_is_540_to_1700_khz_and_tunes_freely(self):
        self.assertEqual((sdr_main.BANDS["am"]["lo"], sdr_main.BANDS["am"]["hi"], sdr_main.BANDS["am"]["grid"]),
                         (540_000, 1_700_000, None))
        self.assertEqual(sdr_main.snap(1_013_000, "am"), 1_013_000)
        self.assertEqual(sdr_main.snap(1_017_500, "am"), 1_017_500)
        self.assertEqual(sdr_main.snap(100_000, "am"), 500_000)                 # below the band (and its margin)
        self.assertEqual(sdr_main.snap(9_000_000, "am"), 1_816_000)             # above it: 1700 kHz + 10 %
        self.assertEqual(sdr_main.snap(1_550_000, "am"), 1_550_000)
        self.assertEqual(sdr_main.snap(98_500_000, "fm"), 98_500_000)           # FM has no channel grid
        self.assertEqual(sdr_main.snap(50_000_000, "fm"), 72_800_000)           # 76 MHz less 10 % of the band
        self.assertEqual(sdr_main.snap(120_000_000, "fm"), 111_200_000)

    def test_an_off_channel_am_frequency_and_step_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            with open(p, "w") as f:
                json.dump({"band": "am", "freq": 1_013_000, "step": 1000}, f)
            st = sdr_main.load_state(p)
            self.assertEqual((st["freq"], st["step"]), (1_013_000, 1000))

    def test_step_text(self):
        self.assertEqual([sdr_main.step_text(s) for s in (1, 500, 1000, 12500, 25000, 1000000)],
                         ["1 Hz", "500 Hz", "1 kHz", "12.5 kHz", "25 kHz", "1 MHz"])

    def test_frequency_text(self):
        self.assertEqual(sdr_main.freq_text(1_010_000, True), "1010 kHz")
        self.assertEqual(sdr_main.freq_text(1_550_500, True), "1550.5 kHz")
        self.assertEqual(sdr_main.freq_text(100_100_000, False), "100.100000 MHz")

    def test_weather_band_is_the_seven_noaa_channels_25_khz_apart(self):
        b = sdr_main.BANDS["wx"]
        self.assertEqual((b["lo"], b["hi"], b["grid"], b["step"]), (162_375_000, 162_600_000, None, 1000))
        self.assertEqual(sdr_main.WX_CHANNELS, [162_400_000, 162_425_000, 162_450_000, 162_475_000, 162_500_000,
                                                162_525_000, 162_550_000])
        self.assertEqual(sdr_main.BAND_ORDER, ["fm", "am", "wx", "cb", "gmrs", "murs", "emerg", "ham", "sw",
                                              "aprs", "sens"])
        for hz in sdr_main.WX_CHANNELS:
            self.assertEqual(sdr_main.snap(hz, "wx"), hz)
        self.assertEqual(sdr_main.snap(162_412_000, "wx"), 162_412_000)         # free tuning: nothing snaps to a channel
        self.assertEqual(sdr_main.snap(162_413_400, "wx"), 162_413_400)
        self.assertEqual(sdr_main.snap(162_460_000, "wx"), 162_460_000)
        self.assertEqual(sdr_main.snap(100_000_000, "wx"), 162_375_000)          # outside the band: the nearest edge
        self.assertEqual(sdr_main.snap(200_000_000, "wx"), 162_600_000)

    def test_channel_names_readout_and_typed_input(self):
        self.assertEqual([sdr_main.wx_channel(f) for f in sdr_main.WX_CHANNELS], [1, 2, 3, 4, 5, 6, 7])
        self.assertIsNone(sdr_main.wx_channel(162_460_000))
        self.assertIsNone(sdr_main.wx_channel(100_000_000))
        self.assertEqual(sdr_main.readout_text(162_450_000, "wx"), "WX3  162.450 MHz")
        self.assertEqual(sdr_main.readout_text(162_460_000, "wx"), "162.460 MHz")      # not on a channel: no name
        self.assertEqual(sdr_main.readout_text(1_010_000, "am"), "1010 kHz")
        self.assertEqual(sdr_main.readout_text(100_100_000, "fm"), "100.100000 MHz")
        p = sdr_main.parse_typed
        self.assertEqual(p("3", "wx"), 162_450_000)                                  # a channel number
        self.assertEqual((p("1", "wx"), p("7", "wx")), (162_400_000, 162_550_000))
        self.assertEqual(p("162.475", "wx"), 162_475_000)                            # or MHz
        self.assertEqual(p("162", "wx"), 162_000_000)                                # a whole number above 7 is MHz
        self.assertEqual(p("0", "wx"), 0.0)
        self.assertEqual(p("1237", "am"), 1_237_000)
        self.assertEqual(p("98.5", "fm"), 98_500_000)
        self.assertEqual(p("3", "fm"), 3_000_000)                                    # channel numbers are weather-only
        for bad in ("", ".", "1.2.3"):
            with self.assertRaises(ValueError):
                p(bad, "wx")

    def test_weather_state_keeps_the_exact_frequency_and_step(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            with open(p, "w") as f:
                json.dump({"band": "wx", "freq": 162_476_000, "step": 500}, f)
            st = sdr_main.load_state(p)
            self.assertEqual((st["band"], st["freq"], st["step"]), ("wx", 162_476_000, 500))
            with open(p, "w") as f:
                json.dump({"band": "wx", "freq": 100_000_000}, f)                    # FM frequency saved as weather
            self.assertEqual(sdr_main.load_state(p)["freq"], 162_550_000)
            with open(p, "w") as f:                                                  # a state from before weather existed
                json.dump({"band": "am", "freq": 1_340_000,
                           "bands": {"fm": {"freq": 93_300_000, "step": 200000}, "am": {"freq": 1_340_000, "step": 10000}}}, f)
            st = sdr_main.load_state(p)
            self.assertEqual(st["bands"]["wx"], {"freq": 162_550_000, "step": 1000})
            self.assertEqual(st["bands"]["fm"], {"freq": 93_300_000, "step": 200000})
            with open(p, "w") as f:
                json.dump({"band": "fm", "bands": {"wx": {"freq": 162_430_000, "step": 7}}}, f)
            self.assertEqual(sdr_main.load_state(p)["bands"]["wx"], {"freq": 162_430_000, "step": 1000})


if __name__ == "__main__":
    unittest.main()
