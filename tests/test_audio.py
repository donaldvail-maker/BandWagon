import os
import sys
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import audio  # noqa: E402
import demod  # noqa: E402
import receiver  # noqa: E402
from test_demod import tone_level  # noqa: E402


class MemSink:
    name = "memory"

    def __init__(self):
        self.chunks, self.closed, self.lock = [], False, threading.Lock()

    def write(self, pcm):
        with self.lock:
            self.chunks.append(pcm)

    def close(self):
        self.closed = True

    def samples(self):
        with self.lock:
            data = b"".join(self.chunks)
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767.0


class FakeFMDevice:
    """A dongle that plays a continuous 1 kHz broadcast-FM signal (phase carries on across reads)."""
    tuner = "FAKE"

    def __init__(self, amp=0.6, noise=0.0):
        self.n, self.phase, self.amp, self.noise, self.closed = 0, 0.0, amp, noise, False
        self.rng = np.random.RandomState(3)

    def set_sample_rate(self, hz): pass
    def reset_buffer(self): pass
    def set_center_freq(self, hz): pass
    def set_gain_auto(self): pass
    def set_gain_db(self, db): pass
    def close(self): self.closed = True

    def read(self, nbytes):
        n = nbytes // 2
        t = (self.n + np.arange(n)) / demod.IN_RATE
        msg = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
        ph = self.phase + 2 * np.pi * demod.DEVIATION * np.cumsum(msg) / demod.IN_RATE
        self.phase, self.n = float(ph[-1]), self.n + n
        z = self.amp * np.exp(1j * ph)
        if self.noise:
            z = z + self.noise * (self.rng.randn(n) + 1j * self.rng.randn(n)) / np.sqrt(2)
        out = np.empty(2 * n, dtype=np.uint8)
        out[0::2] = np.clip(np.round(z.real * 127.5 + 127.5), 0, 255)
        out[1::2] = np.clip(np.round(z.imag * 127.5 + 127.5), 0, 255)
        time.sleep(0.02)                              # roughly real time
        return out.tobytes()


def wait_for(cond, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class AudioOutTests(unittest.TestCase):
    def test_card_order_puts_usb_before_hdmi(self):
        self.assertEqual(audio.order_cards(["vc4hdmi0", "vc4hdmi1", "Device"]), ["Device", "vc4hdmi0", "vc4hdmi1"])
        self.assertEqual(audio.order_cards(["vc4hdmi0", "vc4hdmi1"]), ["vc4hdmi0", "vc4hdmi1"])
        self.assertEqual(audio.order_cards([]), [])

    def test_write_never_blocks_and_drops_oldest(self):
        out = audio.AudioOut(max_blocks=3, sink_factory=lambda: MemSink())      # thread not started: queue fills
        t0 = time.time()
        for i in range(10):
            out.write(bytes([i]) * 4)
        self.assertLess(time.time() - t0, 0.5)
        self.assertEqual(out.dropped, 7)
        self.assertEqual([out.q.get_nowait()[0] for _ in range(3)], [7, 8, 9])

    def test_reports_missing_device_and_recovers(self):
        sinks, calls = [], [0]

        def factory():
            calls[0] += 1
            if calls[0] == 1:
                raise OSError("no card")
            s = MemSink()
            sinks.append(s)
            return s

        out = audio.AudioOut(sink_factory=factory)
        out._stop.wait = lambda t=None: time.sleep(0.05)                       # do not wait 3 s in a test
        out.start()
        try:
            out.write(b"\x01\x00" * 100)
            self.assertTrue(wait_for(lambda: out.status == "ok" and sinks))
            out.write(b"\x02\x00" * 100)
            self.assertTrue(wait_for(lambda: sinks and len(sinks[0].chunks) > 0))
        finally:
            out.stop()
        self.assertTrue(sinks[0].closed)

    def test_write_failure_reopens_the_sink(self):
        class Flaky(MemSink):
            def write(self, pcm):
                raise OSError("card went away")

        made = []

        def factory():
            s = Flaky() if not made else MemSink()
            made.append(s)
            return s

        out = audio.AudioOut(sink_factory=factory)
        out.start()
        try:
            out.write(b"\x00\x00" * 10)
            self.assertTrue(wait_for(lambda: len(made) >= 2))
            out.write(b"\x00\x00" * 10)
            self.assertTrue(wait_for(lambda: made[1].chunks))
        finally:
            out.stop()


class ReceiverAudioTests(unittest.TestCase):
    def make(self, **kw):
        sink = MemSink()
        out = audio.AudioOut(sink_factory=lambda: sink)
        rx = receiver.Receiver(row_hz=20, device_factory=lambda: FakeFMDevice(**kw), audio=out)
        return rx, sink

    def test_fm_tone_comes_out_of_the_speaker_path(self):
        rx, sink = self.make()
        rx.volume = 1.0
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 48000))
            self.assertAlmostEqual(tone_level(sink.samples()[:48000], 1000.0), 0.45, delta=0.06)   # 0.5 of 75 kHz, de-emphasised
            self.assertEqual(rx.audio_status(), "ok")
        finally:
            rx.stop()

    def test_volume_mute_and_squelch(self):
        rx, sink = self.make(amp=0.6)
        rx.volume = 0.5
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 24000))
            half = np.abs(sink.samples()[14400:24000]).max()
            self.assertGreater(half, 0.15)
            self.assertLess(half, 0.30)                   # about 0.45 * 0.5
            rx.muted = True
            n = len(sink.samples())
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n + 24000))
            self.assertEqual(np.abs(sink.samples()[n + 4800:]).max(), 0.0)
            rx.muted = False
            rx.squelch_db = 0.0                           # nothing is that strong: gate must close
            n = len(sink.samples())
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n + 24000))
            self.assertEqual(np.abs(sink.samples()[n + 4800:]).max(), 0.0)
            self.assertFalse(rx.stats["gate"])
            rx.squelch_db = -60.0                         # and a normal station opens it again
            n = len(sink.samples())
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n + 24000))
            self.assertGreater(np.abs(sink.samples()[n + 4800:]).max(), 0.1)
            self.assertTrue(rx.stats["gate"])
        finally:
            rx.stop()

    def test_retune_and_stop_are_clean(self):
        rx, sink = self.make()
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 9600))
            rx.set_freq(101_100_000)
            n = len(sink.samples())
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n + 9600))
        finally:
            t0 = time.time()
            rx.stop()
        self.assertLess(time.time() - t0, 4)
        self.assertTrue(sink.closed)


if __name__ == "__main__":
    unittest.main()
