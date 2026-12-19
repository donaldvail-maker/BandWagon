import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import receiver  # noqa: E402
import spectrum  # noqa: E402

RATE = 2048000


def tone_bytes(offset_hz, n=65536, amp=0.5, rate=RATE):
    t = np.arange(n) / rate
    z = amp * np.exp(2j * np.pi * offset_hz * t)
    i = np.clip(np.round(z.real * 127.5 + 127.5), 0, 255).astype(np.uint8)
    q = np.clip(np.round(z.imag * 127.5 + 127.5), 0, 255).astype(np.uint8)
    out = np.empty(2 * n, dtype=np.uint8)
    out[0::2], out[1::2] = i, q
    return out.tobytes()


class SpectrumTests(unittest.TestCase):
    def test_tone_lands_in_the_right_bin_with_the_right_level(self):
        sp = spectrum.Spectrum(1024)
        freqs = sp.freqs(100e6, RATE)
        for off in (-500000, 0, 250000, 800000):
            row = sp.power_db(spectrum.iq_from_bytes(tone_bytes(off)))
            peak = int(np.argmax(row))
            self.assertLess(abs(freqs[peak] - (100e6 + off)), RATE / 1024 * 1.5, off)
            self.assertGreater(row[peak], -12)           # a 0.5 amplitude tone is about -6 dBFS
            self.assertLess(row[peak], 0)

    def test_noise_floor_is_far_below_tone(self):
        row = spectrum.Spectrum(1024).power_db(spectrum.iq_from_bytes(tone_bytes(100000)))
        self.assertLess(np.median(row), row.max() - 40)

    def test_short_block_returns_none(self):
        self.assertIsNone(spectrum.Spectrum(1024).power_db(spectrum.iq_from_bytes(b"\x80" * 100)))

    def test_odd_length_bytes_are_trimmed(self):
        self.assertEqual(len(spectrum.iq_from_bytes(b"\x80" * 9)), 4)

    def test_resample_keeps_narrow_peaks(self):
        row = np.full(1024, -90.0, dtype=np.float32)
        row[513] = -10.0
        self.assertEqual(spectrum.resample_to_width(row, 300).max(), -10.0)
        self.assertEqual(len(spectrum.resample_to_width(row, 300)), 300)
        self.assertEqual(len(spectrum.resample_to_width(row, 2000)), 2000)

    def test_palette_and_indices(self):
        pal = spectrum.make_palette()
        self.assertEqual(pal.shape, (256, 3))
        self.assertTrue((pal[255] == 255).all())
        idx = spectrum.to_indices(np.array([-200.0, -90.0, -50.0, -10.0, 50.0]), -90.0, -10.0)
        self.assertEqual(list(idx), [0, 0, 127, 255, 255])


class FakeDevice:
    """Plays the part of an RTL-SDR: returns a tone at the tuned offset, can be told to fail."""
    tuner = "FAKE"

    def __init__(self):
        self.freq, self.gain, self.closed, self.fail = 0, "?", False, False

    def set_sample_rate(self, hz): pass
    def reset_buffer(self): pass
    def set_center_freq(self, hz): self.freq = hz
    def set_gain_auto(self): self.gain = "auto"
    def set_gain_db(self, db): self.gain = db
    def close(self): self.closed = True

    def read(self, n):
        if self.fail:
            raise OSError("unplugged")
        time.sleep(0.005)
        return tone_bytes(300000, n=n // 2)


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class ReceiverTests(unittest.TestCase):
    def test_rows_flow_and_settings_reach_the_device(self):
        dev = FakeDevice()
        rx = receiver.Receiver(row_hz=50, device_factory=lambda: dev)
        rx.set_freq(145_500_000)
        rx.set_gain(20.0)
        rx.start()
        try:
            got = []
            self.assertTrue(wait_for(lambda: got.extend(rx.take_rows()) or len(got) >= 3))
            center, row = got[-1]
            self.assertEqual(center, 145_500_000)
            self.assertEqual((dev.freq, dev.gain), (145_500_000, 20.0))
            self.assertEqual(rx.status, "receiving")
            self.assertAlmostEqual(rx.spec.freqs(center, RATE)[int(np.argmax(row))], center + 300000, delta=4000)
            rx.set_freq(433_920_000)
            rx.set_gain(None)
            self.assertTrue(wait_for(lambda: dev.freq == 433_920_000 and dev.gain == "auto"))
        finally:
            rx.stop()
        self.assertTrue(dev.closed)

    def test_dongle_unplug_and_replug(self):
        devs = []

        def factory():
            if len(devs) == 1 and devs[0].fail and not allow_new[0]:
                return None
            d = FakeDevice()
            devs.append(d)
            return d

        allow_new = [False]
        rx = receiver.Receiver(row_hz=50, device_factory=factory)
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: rx.status == "receiving"))
            devs[0].fail = True
            self.assertTrue(wait_for(lambda: rx.status in ("dongle lost", "no dongle")))
            self.assertTrue(devs[0].closed)
            allow_new[0] = True
            self.assertTrue(wait_for(lambda: rx.status == "receiving" and len(devs) == 2, 8))
            rx.take_rows()
            self.assertTrue(wait_for(lambda: len(rx.take_rows()) > 0))
        finally:
            rx.stop()

    def test_stop_is_prompt_with_no_dongle(self):
        rx = receiver.Receiver(device_factory=lambda: None)
        rx.start()
        time.sleep(0.3)
        t0 = time.time()
        rx.stop()
        self.assertLess(time.time() - t0, 3.5)
        self.assertEqual(rx.status, "no dongle")


if __name__ == "__main__":
    unittest.main()
