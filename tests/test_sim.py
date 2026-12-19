import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import demod  # noqa: E402
import sim  # noqa: E402
import spectrum  # noqa: E402
from test_demod import tone_level  # noqa: E402


class SimTests(unittest.TestCase):
    def test_loop_is_seamless_and_demodulates_to_both_tones(self):
        for rate in (1_920_000, 960_000):
            d = sim.SimDevice(realtime=False)
            d.set_sample_rate(rate)
            w = demod.WFM(in_rate=rate)
            blk = 131072 * rate // 1_920_000
            parts = [w.process(spectrum.iq_from_bytes(d.read(blk))) for _ in range(70)]    # runs across the loop point
            a = np.concatenate(parts)
            self.assertGreater(tone_level(a, 1000.0), 0.30)
            self.assertGreater(tone_level(a, 440.0), 0.12)
            self.assertLess(np.max(np.abs(np.diff(a[4800:]))), 0.25)                       # no click at the loop point

    def test_read_is_paced_in_real_time(self):
        d = sim.SimDevice(realtime=True)
        d.set_sample_rate(960_000)
        d.reset_buffer()
        t0 = time.time()
        for _ in range(6):
            d.read(65536)                                                                  # 6 x 34 ms
        self.assertGreater(time.time() - t0, 0.15)
        self.assertLess(time.time() - t0, 0.5)


if __name__ == "__main__":
    unittest.main()
