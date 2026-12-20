"""Drives the real app headless (simulated dongle, audio to a WAV file) with injected mouse clicks on the on-screen
volume / mute / squelch buttons and checks what it saved."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SDR = os.path.join(HERE, "..", "sdr")


def run_app(inject, data, extra=None, seconds=9):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDR_SIMULATE="1", SDR_AUTOQUIT=str(seconds),
               SDR_AUDIO_FILE=os.path.join(data, "out.wav"), BANDWAGON_APP_DATA=data, SDR_INJECT=inject)
    env.update(extra or {})
    r = subprocess.run([sys.executable, os.path.join(SDR, "sdr_main.py")], cwd=SDR, env=env,
                       capture_output=True, text=True, timeout=60)
    return r


def state(data):
    with open(os.path.join(data, "state.json")) as f:
        return json.load(f)


class ButtonTests(unittest.TestCase):
    def test_clicks_change_volume_mute_and_squelch_and_are_saved(self):
        with tempfile.TemporaryDirectory() as d:
            # volume 0.70: two "-" clicks and one "+" click -> 0.65; then Mute; then squelch "+" twice
            r = run_app("click:69:75 click:69:75 click:215:75 click:292:75 click:601:75 click:601:75", d)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertAlmostEqual(st["volume"], 0.65, places=2)
            self.assertTrue(st["muted"])
            self.assertEqual(st["squelch"], -55)

    def test_volume_buttons_stop_at_the_ends_and_unmute(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("click:292:75 " + "click:215:75 " * 10, d, seconds=10)          # mute, then 10 x "+"
            self.assertEqual(r.returncode, 0)
            st = state(d)
            self.assertEqual(st["volume"], 1.0)
            self.assertFalse(st["muted"])                                              # raising the volume unmutes

    def test_keyboard_and_buttons_agree(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("- - click:215:75 m", d)
            self.assertEqual(r.returncode, 0)
            st = state(d)
            self.assertAlmostEqual(st["volume"], 0.65, places=2)
            self.assertTrue(st["muted"])

    AM_BTN, FM_BTN, WX_BTN = "click:1015:17", "click:1099:17", "click:1183:17"        # the AM | FM | WX buttons
    SCAN_BTN = "click:1179:112"                                                        # appears on the weather band

    def test_am_button_switches_band_and_each_band_remembers_its_own_frequency(self):
        with tempfile.TemporaryDirectory() as d:
            # FM 100.0 -> AM (1010 kHz, step 10): up 2 steps -> 1030; -> FM: down 1 step -> 99.9; -> AM again
            r = run_app("%s right right %s left %s" % (self.AM_BTN, self.FM_BTN, self.AM_BTN), d, seconds=10)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["band"], st["freq"], st["step"]), ("am", 1_030_000, 10000))
            self.assertEqual(st["bands"]["fm"], {"freq": 99_900_000, "step": 100000})
            self.assertIn("band am freq 1010000", r.stdout)
            self.assertIn("band fm freq 100000000", r.stdout)

    def test_b_key_goes_round_fm_am_weather_cb_ham(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("b", d, seconds=6)
            self.assertEqual(state(d)["band"], "am")
            r = run_app("b", d, seconds=6)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(state(d)["band"], "wx")                                   # remembered, then the next one
            r = run_app("b b b b", d, seconds=8)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(state(d)["band"], "ham20")                                # CB, GMRS, MURS, the last ham band
            r = run_app("b", d, seconds=6)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(state(d)["band"], "sw31")                                 # then the last shortwave band
            r = run_app("b", d, seconds=6)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(state(d)["band"], "fm")                                   # and round again

    def test_wx_button_selects_the_weather_band_at_its_saved_channel(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app(self.WX_BTN, d, seconds=7)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["band"], st["freq"], st["step"]), ("wx", 162_550_000, 1000))
            self.assertIn("band wx freq 162550000", r.stdout)
            r = run_app("%s %s" % (self.AM_BTN, self.WX_BTN), d, seconds=8)             # round trips keep each band's own place
            self.assertEqual(state(d)["bands"]["am"], {"freq": 1_010_000, "step": 10000})

    def test_weather_tunes_freely_by_the_step_and_stops_at_the_band_edges(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s left left up down" % self.WX_BTN, d, seconds=9)             # 1 kHz steps, not channels
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["freq"], st["step"]), (162_548_000, 1000))
            run_app("up up left", d, seconds=7)                                         # step 1 -> 5 -> 10 kHz
            st = state(d)
            self.assertEqual((st["freq"], st["step"]), (162_538_000, 10000))
            run_app("up up up left left left", d, seconds=8)                            # step 100 kHz: runs into the edge
            self.assertEqual(state(d)["freq"], 162_375_000)
            run_app("right right right", d, seconds=7)
            self.assertEqual(state(d)["freq"], 162_600_000)
            run_app("down " * 12 + "left", d, seconds=11)                               # the finest step is 1 Hz
            st = state(d)
            self.assertEqual((st["freq"], st["step"]), (162_599_999, 1))

    def test_step_buttons_change_the_step_on_every_band(self):
        minus, plus = "click:777:41", "click:953:41"
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s %s" % (self.WX_BTN, plus, plus), d, seconds=8)          # 1 kHz -> 5 -> 10 kHz
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual(state(d)["step"], 10000)
            run_app(" ".join([minus] * 5), d, seconds=9)                               # 10 -> 5 -> 1 kHz -> 500 -> 100 -> 10 Hz
            self.assertEqual(state(d)["step"], 10)
            run_app("left", d, seconds=6)                                              # and the step really is used
            st = state(d)
            self.assertEqual((st["step"], st["freq"]), (10, 162_549_990))
            run_app("%s %s %s" % (self.AM_BTN, plus, plus), d, seconds=8)              # AM: 10 kHz -> 12.5 -> 25 kHz
            self.assertEqual(state(d)["step"], 25000)
            run_app("%s %s" % (self.FM_BTN, minus), d, seconds=8)                      # FM: 100 kHz -> 25 kHz
            self.assertEqual(state(d)["step"], 25000)

    def test_typed_weather_channel_number_or_exact_mhz(self):
        with tempfile.TemporaryDirectory() as d:
            run_app("%s f 3 RETURN" % self.WX_BTN, d, seconds=8)
            self.assertEqual(state(d)["freq"], 162_450_000)                             # channel 3
            run_app("f 1 6 2 . 4 6 RETURN", d, seconds=8)
            self.assertEqual(state(d)["freq"], 162_460_000)                             # 162.46 MHz stays 162.46 MHz
            run_app("f 1 6 2 . 4 2 6 5 RETURN", d, seconds=9)
            self.assertEqual(state(d)["freq"], 162_426_500)                             # even between kHz
            run_app("f 7 RETURN", d, seconds=7)
            self.assertEqual(state(d)["freq"], 162_550_000)
            run_app("f 1 RETURN", d, seconds=7)
            self.assertEqual(state(d)["freq"], 162_400_000)

    def test_clicking_the_weather_spectrum_tunes_to_the_step_not_the_channel(self):
        with tempfile.TemporaryDirectory() as d:
            # the view is 240 kHz centered on 162.4875 MHz: x = 462 is 162.4513 MHz, which rounds to 162.451 at 1 kHz
            r = run_app("%s m m click:462:200" % self.WX_BTN, d, seconds=8)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual(state(d)["freq"], 162_451_000)

    def test_scan_tunes_to_the_strongest_weather_channel(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s m m %s" % (self.WX_BTN, self.SCAN_BTN), d, seconds=10)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("wx scan start", r.stdout)
            self.assertEqual(state(d)["freq"], 162_450_000)         # the simulator's strong channel, WX3 (WX7 is weaker)
            m = re.search(r"wx scan (.*) noise", r.stdout)
            self.assertIsNotNone(m, r.stdout[-800:])
            lv = {int(a): float(b) for a, b in re.findall(r"WX(\d):([+-][\d.]+)", m.group(1))}
            self.assertEqual(sorted(lv), [1, 2, 3, 4, 5, 6, 7])
            self.assertGreater(lv[3], 20)
            self.assertGreater(lv[7], 10)
            self.assertLess(lv[3] - lv[7], 30)
            for ch in (1, 2, 4, 5, 6):
                self.assertLess(lv[ch], 3.0, "WX%d" % ch)

    def test_scan_does_nothing_outside_the_weather_band(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s s" % self.SCAN_BTN, d, seconds=7)                           # the button is hidden; S is ignored
            self.assertEqual(r.returncode, 0)
            self.assertNotIn("wx scan", r.stdout)
            self.assertEqual(state(d)["band"], "fm")

    def test_am_tuning_stops_just_past_the_us_band_edges_and_the_step_can_change(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s up up up f 1 RETURN" % self.AM_BTN, d, seconds=9)          # 1 kHz is below the band
            self.assertEqual(r.returncode, 0)
            st = state(d)
            self.assertEqual((st["freq"], st["step"]), (500_000, 100000))              # 540 less the margin (and the
            r = run_app("f 9 9 9 9 RETURN", d, seconds=7)                              # dongle's 500 kHz floor)
            self.assertEqual(state(d)["freq"], 1_816_000)                              # 1700 + 116 kHz margin
            r = run_app("right right", d, seconds=7)                                   # stepping up cannot go further
            self.assertEqual(state(d)["freq"], 1_816_000)

    def test_typed_frequency_is_kilohertz_on_am_and_megahertz_on_fm(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s f 1 2 3 7 RETURN" % self.AM_BTN, d, seconds=9)
            self.assertEqual(state(d)["freq"], 1_237_000)                              # exactly 1237 kHz, no channel lock
            r = run_app("%s f 9 8 . 5 RETURN" % self.FM_BTN, d, seconds=9)
            self.assertEqual(state(d)["freq"], 98_500_000)
            self.assertEqual(r.returncode, 0)

    def test_the_app_does_not_open_the_sound_card_itself(self):
        """pygame.init() would start pygame's audio mixer, which grabs the card and blocks aplay."""
        with tempfile.TemporaryDirectory() as d:
            r = run_app("", d, seconds=4)
            self.assertEqual(r.returncode, 0)
        with open(os.path.join(SDR, "sdr_main.py")) as f:
            src = "\n".join(line.split("#")[0] for line in f.read().splitlines())      # code only, no comments
        self.assertNotIn("pygame.init()", src)
        self.assertNotIn("pygame.mixer", src)


if __name__ == "__main__":
    unittest.main()
