"""Gain buttons on screen, and the overload measure (the share of samples at the converter's limit)."""
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
import receiver  # noqa: E402
from test_audio import wait_for  # noqa: E402
from test_ui import run_app, state  # noqa: E402

GAIN_DOWN, GAIN_UP = "click:561:41", "click:737:41"


class ClipDongle:
    """Every block has `share` of its bytes at 0 or 255, the rest mid-scale."""

    def __init__(self, share):
        self.share, self.tuner, self.serial, self.hf_direct = share, "R820T", "1", False

    def set_sample_rate(self, hz): pass
    def set_center_freq(self, hz): pass
    def reset_buffer(self): pass
    def set_gain_auto(self): pass
    def set_gain_db(self, db): pass
    def close(self): pass

    def read(self, nbytes):
        time.sleep(0.01)
        k = int(nbytes * self.share)
        return bytes([0, 255]) * (k // 2) + bytes([127]) * (nbytes - k // 2 * 2)


class ClipMeasureTests(unittest.TestCase):
    def measure(self, share):
        rx = receiver.Receiver(device_factory=lambda: ClipDongle(share))
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: rx.stats["blocks"] > 40, 8.0))
            return rx.stats["clip_pct"]
        finally:
            rx.stop()

    def test_a_steady_share_of_clipped_samples_is_measured(self):
        self.assertAlmostEqual(self.measure(0.02), 2.0, delta=0.1)

    def test_no_clipping_measures_zero(self):
        self.assertLess(self.measure(0.0), 0.001)


class GainButtonTests(unittest.TestCase):
    def test_gain_buttons_step_through_the_tuner_gains_and_are_saved(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s" % (GAIN_DOWN, GAIN_DOWN), d, seconds=6)          # 20.7 -> 19.7 -> 16.6 dB
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual(state(d)["gain"], 16.6)
            self.assertIn("gain 16.6", r.stdout)
            run_app(GAIN_UP, d, seconds=5)                                         # -> 19.7 dB
            self.assertEqual(state(d)["gain"], 19.7)

    def test_from_auto_gain_the_buttons_start_at_20_7_db(self):
        with tempfile.TemporaryDirectory() as d:
            run_app("a %s" % GAIN_UP, d, seconds=6)
            self.assertEqual(state(d)["gain"], 22.9)


if __name__ == "__main__":
    unittest.main()
