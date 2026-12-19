import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import demod  # noqa: E402
import spectrum  # noqa: E402

FS = demod.IN_RATE


def fm_signal(seconds, tone_hz=1000.0, tone_amp=0.5, pilot=0.0, noise=0.0, carrier_off=0.0, amp=0.6, seed=1,
              rate=FS):
    """Synthetic broadcast-FM I/Q at `rate`, returned as the raw interleaved 8-bit bytes a dongle would send."""
    n = int(rate * seconds)
    t = np.arange(n) / rate
    msg = tone_amp * np.sin(2 * np.pi * tone_hz * t) + pilot * np.sin(2 * np.pi * 19000.0 * t)
    phase = 2 * np.pi * (demod.DEVIATION * np.cumsum(msg) / rate + carrier_off * t)
    z = amp * np.exp(1j * phase)
    if noise:
        r = np.random.RandomState(seed)
        z = z + noise * (r.randn(n) + 1j * r.randn(n)) / np.sqrt(2)
    out = np.empty(2 * n, dtype=np.uint8)
    out[0::2] = np.clip(np.round(z.real * 127.5 + 127.5), 0, 255)
    out[1::2] = np.clip(np.round(z.imag * 127.5 + 127.5), 0, 255)
    return out.tobytes()


def run(raw, chunk_bytes, rate=FS):
    w = demod.WFM(in_rate=rate)
    parts = []
    for i in range(0, len(raw), chunk_bytes):
        parts.append(w.process(spectrum.iq_from_bytes(raw[i:i + chunk_bytes])))
    return np.concatenate(parts), w


def tone_level(audio, hz):
    """Amplitude of a sine at hz, found by correlating with it (skips the first 0.1 s while filters settle)."""
    a = audio[4800:]
    t = np.arange(len(a)) / demod.OUT_RATE
    return 2.0 * abs(np.mean(a * np.exp(-2j * np.pi * hz * t)))


class DemodTests(unittest.TestCase):
    def test_recovers_tone_at_right_frequency_and_level(self):
        audio, _ = run(fm_signal(1.0), 131072)
        self.assertAlmostEqual(len(audio), 48000, delta=60)
        lvl = tone_level(audio, 1000.0)
        deemph = 1.0 / np.sqrt(1.0 + (2 * np.pi * 1000 * 75e-6) ** 2)
        self.assertAlmostEqual(lvl, 0.5 * deemph, delta=0.03)      # 0.5 of 75 kHz deviation, minus de-emphasis
        for other in (500.0, 2000.0, 3000.0):
            self.assertLess(tone_level(audio, other), 0.02)

    def test_light_tier_960k_gives_the_same_audio(self):
        raw = fm_signal(1.0, tone_amp=0.4, pilot=0.1, rate=960_000)
        audio, _ = run(raw, 65536, rate=960_000)
        self.assertAlmostEqual(len(audio), 48000, delta=60)
        deemph = 1.0 / np.sqrt(1.0 + (2 * np.pi * 1000 * 75e-6) ** 2)
        self.assertAlmostEqual(tone_level(audio, 1000.0), 0.4 * deemph, delta=0.03)
        self.assertLess(tone_level(audio, 19000.0), 0.003)

    def test_odd_chunk_sizes_match_one_big_block(self):
        raw = fm_signal(0.6, tone_hz=700.0)
        whole, _ = run(raw, len(raw))
        odd, _ = run(raw, 100002)               # not a multiple of the decimation factors
        n = min(len(whole), len(odd))
        self.assertLess(abs(len(whole) - len(odd)), 8)
        self.assertLess(np.max(np.abs(whole[2000:n] - odd[2000:n])), 0.02)

    def test_no_steps_at_block_boundaries(self):
        audio, _ = run(fm_signal(0.6, tone_hz=300.0), 65536)
        self.assertLess(np.max(np.abs(np.diff(audio[2000:]))), 0.05)   # a 300 Hz tone changes slowly

    def test_stereo_pilot_is_removed(self):
        audio, _ = run(fm_signal(1.0, tone_amp=0.4, pilot=0.1), 131072)
        self.assertLess(tone_level(audio, 19000.0), 0.003)             # 0.1 pilot must not reach the speaker
        self.assertGreater(tone_level(audio, 1000.0), 0.3)

    def test_off_tuned_carrier_has_no_dc(self):
        audio, _ = run(fm_signal(1.5, carrier_off=20000.0), 131072)
        self.assertLess(abs(float(np.mean(audio[48000:]))), 0.03)

    def test_noise_only_is_far_louder_in_power_than_it_is_clean_and_power_reading_tracks(self):
        _, w_sig = run(fm_signal(0.3, amp=0.6), 131072)
        _, w_weak = run(fm_signal(0.3, amp=0.05), 131072)
        self.assertGreater(w_sig.power_db, w_weak.power_db + 15)

    def test_pcm_conversion(self):
        a = np.array([0.0, 0.5, -0.5, 2.0, -2.0], dtype=np.float32)
        pcm = np.frombuffer(demod.to_pcm16(a, volume=1.0), dtype="<i2")
        self.assertEqual(list(pcm), [0, 16383, -16383, 32767, -32767])
        self.assertEqual(demod.to_pcm16(a, gate_open=False), bytes(10))
        self.assertEqual(list(np.frombuffer(demod.to_pcm16(a, volume=0.5), dtype="<i2"))[1], 8191)


if __name__ == "__main__":
    unittest.main()
