"""Swapping dongles while the receiver runs: one is unplugged mid-stream, nothing is plugged in for a moment, then a
different one is plugged in. The receiver must carry on with the same station, and a dongle without the V4's
upconverter must get direct sampling below 24 MHz (and not above)."""
import os
import sys
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import demod  # noqa: E402
import receiver  # noqa: E402
from test_audio import MemSink, wait_for, audio as audio_mod  # noqa: E402
from test_demod import tone_level  # noqa: E402
from test_wx import quantize  # noqa: E402

OFF = 30_000


class FakeDongle:
    """Plays an upper-sideband 1 kHz tone at the dial (30 kHz below the center). calls: every setting, in order.
    unplug(): the next read fails, as librtlsdr's does when the stick is pulled out."""

    def __init__(self, name, hf_direct):
        self.tuner, self.serial, self.hf_direct = name, "00000001", hf_direct
        self.calls, self.srate, self.n, self.gone, self.closed = [], 240_000, 0, threading.Event(), False

    def set_sample_rate(self, hz):
        self.srate = int(hz)
        self.calls.append(("rate", self.srate))

    def set_center_freq(self, hz):
        self.calls.append(("freq", int(hz)))

    def set_direct_sampling(self, mode):
        self.calls.append(("direct", mode))

    def reset_buffer(self): pass
    def set_gain_auto(self): pass
    def set_gain_db(self, db): pass

    def close(self):
        self.closed = True

    def unplug(self):
        self.gone.set()

    def read(self, nbytes):
        if self.gone.is_set():
            raise OSError("read failed (-1) - dongle unplugged?")
        n = nbytes // 2
        t = (self.n + np.arange(n)) / self.srate
        self.n += n
        time.sleep(0.02)
        return quantize(0.2 * np.exp(2j * np.pi * (1000.0 - OFF) * t))


class HotSwapTests(unittest.TestCase):
    def test_swap_v4_for_a_dongle_without_the_upconverter_mid_stream(self):
        v4, v3 = FakeDongle("R828D", hf_direct=False), FakeDongle("R820T", hf_direct=True)
        plugged = [v4]                                    # what is in the USB port right now (None = nothing)

        def factory():
            return plugged[0]
        sink = MemSink()
        rx = receiver.Receiver(rate=demod.IN_RATE, row_hz=20, device_factory=factory,
                               audio=audio_mod.AudioOut(sink_factory=lambda: sink))
        rx.volume = 1.0
        rx.set_mode("usb", 7_200_000)                     # 40 m
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 48000, 12.0))
            self.assertNotIn("direct", [c[0] for c in v4.calls], "the V4 reaches HF by itself")
            self.assertIn(("freq", 7_230_000), v4.calls)
            plugged[0] = None
            v4.unplug()                                   # pulled out ...
            self.assertTrue(wait_for(lambda: rx.status == "no dongle", 8.0))
            self.assertTrue(v4.closed)
            plugged[0] = v3                               # ... and the other one plugged in
            self.assertTrue(wait_for(lambda: rx.status == "receiving", 8.0))
            n0 = len(sink.samples())
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n0 + 72000, 12.0))
            self.assertGreater(tone_level(sink.samples()[n0 + 24000:], 1000.0), 0.3)     # same station, same audio
            first = [c for c in v3.calls if c[0] in ("direct", "freq")][:2]
            self.assertEqual(first, [("direct", 2), ("freq", 7_230_000)], "direct sampling before the tuning")
            self.assertTrue(rx.direct)
            rx.set_mode("nfm", 146_520_000)               # 2 m: the normal tuner again
            self.assertTrue(wait_for(lambda: ("freq", 146_550_000) in v3.calls, 8.0))
            i = v3.calls.index(("freq", 146_550_000))
            self.assertEqual(v3.calls[i - 1], ("direct", 0))
            self.assertTrue(wait_for(lambda: not rx.direct, 4.0))
            rx.set_mode("am", 1_010_000)                  # and back down to HF
            self.assertTrue(wait_for(lambda: ("freq", 1_040_000) in v3.calls, 8.0))
            self.assertEqual(v3.calls[v3.calls.index(("freq", 1_040_000)) - 1], ("direct", 2))
        finally:
            rx.stop()

    def test_changing_station_inside_hf_does_not_toggle_direct_sampling(self):
        d = FakeDongle("R820T", hf_direct=True)
        rx = receiver.Receiver(device_factory=lambda: d)
        rx.set_mode("lsb", 3_850_000)
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: ("freq", 3_880_000) in d.calls, 8.0))
            rx.set_freq(3_851_000)
            self.assertTrue(wait_for(lambda: ("freq", 3_881_000) in d.calls, 8.0))
            self.assertEqual([c for c in d.calls if c[0] == "direct"], [("direct", 2)])
        finally:
            rx.stop()


if __name__ == "__main__":
    unittest.main()
