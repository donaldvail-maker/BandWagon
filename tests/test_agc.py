"""Auto gain: when it steps down or up, settings from before (the dongle's own automatic gain) carry over, and the
Auto button and the manual - / + buttons work together."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
sys.path.insert(0, HERE)
import sdr_main  # noqa: E402
from test_ui import run_app, state  # noqa: E402

AUTO_BTN, GAIN_DOWN, GAIN_UP = "click:696:41", "click:561:41", "click:737:41"


class StepTests(unittest.TestCase):
    def test_overload_steps_down_fast(self):
        self.assertEqual(sdr_main.agc_step(4.0, 60.0), -3)              # FM broadcast at 28 dB on a V4
        self.assertEqual(sdr_main.agc_step(0.05, 30.0), -1)

    def test_too_full_steps_down(self):
        self.assertEqual(sdr_main.agc_step(0.0, 50.0), -1)

    def test_well_used_stays(self):
        self.assertEqual(sdr_main.agc_step(0.0, 31.8), 0)                # FM broadcast at 20.7 dB
        self.assertEqual(sdr_main.agc_step(0.0, sdr_main.AGC_LOW), 0)

    def test_quiet_steps_up_faster_when_nearly_empty(self):
        self.assertEqual(sdr_main.agc_step(0.0, 0.4), 3)                 # weather band at 20.7 dB
        self.assertEqual(sdr_main.agc_step(0.0, 12.0), 1)

    def test_no_step_up_while_anything_clips(self):
        self.assertEqual(sdr_main.agc_step(sdr_main.AGC_CLIP / 2, 10.0), 0)

    def test_settles_on_a_v4s_fm_broadcast_numbers(self):
        # level / clipped measured on a V4 at each gain on FM broadcast; walking from 0 dB ends at 20.7 dB
        meas = {0.0: (2.0, 0.0), 7.7: (6.7, 0.0), 14.4: (13.5, 0.0), 20.7: (31.8, 0.0), 28.0: (60.5, 4.07)}

        def at(g):
            ks = sorted(meas)
            lo = max(k for k in ks if k <= g)
            hi = min((k for k in ks if k >= g), default=ks[-1])
            if hi == lo:
                return meas[lo]
            t = (g - lo) / (hi - lo)
            return tuple(meas[lo][i] + t * (meas[hi][i] - meas[lo][i]) for i in range(2))
        gains = [g for g in sdr_main.GAINS if g <= 28.0]
        i = 0
        for _ in range(60):
            lvl, clip = at(gains[i])
            i = min(max(i + sdr_main.agc_step(clip, lvl), 0), len(gains) - 1)
        self.assertTrue(14.4 < gains[i] <= 22.9, gains[i])


class StateTests(unittest.TestCase):
    def load(self, saved):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            with open(p, "w") as f:
                json.dump(saved, f)
            return sdr_main.load_state(p)

    def test_old_automatic_gain_becomes_auto_gain(self):
        st = self.load({"gain": None})
        self.assertTrue(st["agc"])
        self.assertEqual(st["gain"], 20.7)

    def test_manual_gain_is_kept_and_snapped(self):
        st = self.load({"gain": 33.0, "agc": False})
        self.assertFalse(st["agc"])
        self.assertEqual(st["gain"], 32.8)

    def test_default_is_manual(self):
        st = self.load({})
        self.assertFalse(st["agc"])
        st = self.load({"gain": 28.0})                                   # saved before auto gain existed
        self.assertFalse(st["agc"])


class ButtonTests(unittest.TestCase):
    def test_picture_has_the_auto_button(self):
        with tempfile.TemporaryDirectory() as d:
            shot = os.path.join(d, "shot.png")
            r = run_app(AUTO_BTN, d, extra={"SDR_SHOT": shot, "SDR_SHOT_AT": "6"})
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertTrue(os.path.getsize(shot) > 10000)

    def test_auto_button_turns_it_on_and_minus_back_to_manual(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app(AUTO_BTN, d)                                      # starts manual; the button turns auto on
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertTrue(state(d)["agc"])
            self.assertIn("auto gain on", r.stdout + r.stderr)
            r = run_app(GAIN_DOWN, d)                                     # - by hand: manual from then on
            self.assertEqual(r.returncode, 0)
            self.assertFalse(state(d)["agc"])
            self.assertIn("auto gain off", r.stdout + r.stderr)

    def test_a_key_toggles(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("a", d)
            self.assertEqual(r.returncode, 0)
            self.assertTrue(state(d)["agc"])
            r = run_app("a", d)
            self.assertFalse(state(d)["agc"])


if __name__ == "__main__":
    unittest.main()
