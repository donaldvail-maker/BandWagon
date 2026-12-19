import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import demod  # noqa: E402
import receiver  # noqa: E402
import sim  # noqa: E402
import spectrum  # noqa: E402
from test_audio import MemSink, FakeFMDevice, wait_for, audio as audio_mod  # noqa: E402
from test_demod import tone_level  # noqa: E402

RATE = demod.AM.RATE                 # 240 ksps
OFF = demod.AM.OFFSET                # the dongle is tuned this far above the station


def am_signal(seconds, carriers=((0.0, 0.5, 1000.0, 0.5),), rate=RATE, dc=0.0, noise=0.0, seed=1):
    """Synthetic AM I/Q as the raw 8-bit bytes the dongle sends. carriers = (offset from the station in Hz, amplitude,
    tone Hz, modulation index)...; the dongle is tuned OFF above the station, so the station is at -OFF. `dc` is the
    dongle's own DC spike at the center."""
    n = int(rate * seconds)
    t = np.arange(n) / rate
    z = np.full(n, dc, dtype=np.complex128)
    for off, amp, tone, m in carriers:
        z += amp * (1.0 + m * np.sin(2 * np.pi * tone * t)) * np.exp(2j * np.pi * (off - OFF) * t)
    if noise:
        r = np.random.RandomState(seed)
        z += noise * (r.randn(n) + 1j * r.randn(n)) / np.sqrt(2)
    out = np.empty(2 * n, dtype=np.uint8)
    out[0::2] = np.clip(np.round(z.real * 127.5 + 127.5), 0, 255)
    out[1::2] = np.clip(np.round(z.imag * 127.5 + 127.5), 0, 255)
    return out.tobytes()


def run_am(raw, chunk_bytes, offset=OFF):
    d = demod.AM(in_rate=RATE, offset_hz=offset)
    parts = [d.process(spectrum.iq_from_bytes(raw[i:i + chunk_bytes])) for i in range(0, len(raw), chunk_bytes)]
    return np.concatenate(parts), d


class AmDemodTests(unittest.TestCase):
    def test_runs_at_240k_with_a_30k_offset(self):
        self.assertEqual((demod.AM.RATE, demod.AM.OFFSET), (240_000, 30_000))
        self.assertEqual((receiver.AM_RATE, receiver.AM_OFFSET), (240_000, 30_000))

    def test_recovers_tone_at_the_modulation_depth(self):
        audio, _ = run_am(am_signal(1.5), 16384)
        self.assertAlmostEqual(len(audio), 72000, delta=100)
        self.assertAlmostEqual(tone_level(audio, 1000.0), 0.5 * demod.AM.AM_GAIN, delta=0.04)     # index 0.5 -> 0.5
        for other in (500.0, 2000.0, 3000.0):
            self.assertLess(tone_level(audio, other), 0.02)

    def test_loudness_does_not_depend_on_signal_strength(self):
        """The carrier AGC: a signal 12 dB weaker comes out at the same level."""
        loud, _ = run_am(am_signal(1.5, [(0.0, 0.6, 1000.0, 0.5)]), 16384)
        weak, _ = run_am(am_signal(1.5, [(0.0, 0.15, 1000.0, 0.5)]), 16384)
        self.assertAlmostEqual(tone_level(loud, 1000.0), tone_level(weak, 1000.0), delta=0.05)

    def test_tuned_off_the_carrier_by_a_little_still_works(self):
        audio, _ = run_am(am_signal(1.5, [(1500.0, 0.5, 1000.0, 0.5)]), 16384)                # crystal error, 1.5 kHz
        self.assertAlmostEqual(tone_level(audio, 1000.0), 0.5, delta=0.05)

    def test_a_weak_station_beside_a_strong_dongle_dc_spike(self):
        """The real problem: the dongle's DC spike was 17-21 dB above the noise, far stronger than the stations. Tuned
        on top of the carrier the AGC locks onto the spike. With the offset the spike is filtered out and the weak
        station comes out at its full modulation depth."""
        raw = am_signal(2.0, [(0.0, 0.05, 1000.0, 0.5)], dc=0.4)                                 # spike 18 dB over the carrier
        audio, d = run_am(raw, 16384)
        self.assertAlmostEqual(tone_level(audio, 1000.0), 0.5, delta=0.06)
        self.assertLess(d.power_db, 20 * np.log10(0.05) + 2.0)                                    # power is the carrier, not the spike
        # without the shift the station is outside the channel filter and only the spike is left
        wrong, _ = run_am(raw, 16384, offset=0)
        self.assertLess(tone_level(wrong, 1000.0), 0.05)

    def test_rejects_the_adjacent_channel(self):
        """A station 10 kHz away, as strong and modulated at 600 Hz, must be at least 30 dB down (US spacing)."""
        raw = am_signal(1.5, [(0.0, 0.3, 1000.0, 0.5), (10_000.0, 0.3, 600.0, 0.5)])
        audio, _ = run_am(raw, 16384)
        wanted, leak = tone_level(audio, 1000.0), tone_level(audio, 600.0)
        self.assertGreater(wanted, 0.4)
        self.assertLess(leak, wanted / 31.6, "adjacent channel only %.1f dB down" % (20 * np.log10(wanted / max(leak, 1e-9))))
        raw = am_signal(1.5, [(0.0, 0.3, 1000.0, 0.5), (-9_000.0, 0.3, 600.0, 0.5)])             # 9 kHz: the rest of the world
        audio, _ = run_am(raw, 16384)
        self.assertLess(tone_level(audio, 600.0), tone_level(audio, 1000.0) / 20)

    def test_chunking_is_seamless_and_chunk_size_does_not_matter(self):
        raw = am_signal(1.2)
        a, _ = run_am(raw, 16384)
        b, _ = run_am(raw, 7000)                                       # odd chunk sizes: the shift pattern must carry on
        n = min(len(a), len(b))
        self.assertLess(np.max(np.abs(a[4800:n] - b[4800:n])), 0.02)
        self.assertLess(np.max(np.abs(np.diff(a[4800:]))), 0.2)        # no clicks at block boundaries

    def test_power_reading_and_empty_input(self):
        _, d = run_am(am_signal(0.6, [(0.0, 0.5, 1000.0, 0.0)]), 16384)
        self.assertAlmostEqual(d.power_db, 20 * np.log10(0.5), delta=1.0)
        d.reset()
        self.assertEqual(len(d.process(np.zeros(10, dtype=np.complex64))), 0)

    def test_noise_only_input_stays_finite_and_bounded(self):
        audio, d = run_am(am_signal(1.0, [], noise=0.1), 16384)
        self.assertTrue(np.all(np.isfinite(audio)))
        self.assertLess(np.abs(audio).max(), 4.0)
        self.assertEqual(len(demod.to_pcm16(audio, 1.0)), 2 * len(audio))


class ModeSwitchTests(unittest.TestCase):
    class FakeAmDevice(FakeFMDevice):
        """Plays a 1 kHz AM station (30 kHz below the center, plus a DC spike) when tuned below 30 MHz and a 1 kHz FM
        station otherwise, and remembers every sample rate it was given."""
        def __init__(self):
            super().__init__()
            self.freq, self.srate, self.rate_calls = 100_000_000, demod.IN_RATE, []

        def set_sample_rate(self, hz):
            self.srate = hz
            self.rate_calls.append(hz)

        def set_center_freq(self, hz):
            self.freq = hz

        def read(self, nbytes):
            if self.freq >= 30_000_000:
                return super().read(nbytes)
            n = nbytes // 2
            t = (self.n + np.arange(n)) / self.srate
            self.n += n
            z = 0.1 * (1.0 + 0.5 * np.sin(2 * np.pi * 1000.0 * t)) * np.exp(-2j * np.pi * OFF * t) + 0.3
            out = np.empty(2 * n, dtype=np.uint8)
            out[0::2] = np.clip(np.round(z.real * 127.5 + 127.5), 0, 255)
            out[1::2] = np.clip(np.round(z.imag * 127.5 + 127.5), 0, 255)
            time.sleep(0.02)
            return out.tobytes()

    def test_switching_band_changes_demodulator_rate_and_tuning_together(self):
        sink, devs = MemSink(), []

        def factory():
            devs.append(self.FakeAmDevice())
            return devs[-1]
        rx = receiver.Receiver(rate=demod.IN_RATE, row_hz=20, device_factory=factory,
                               audio=audio_mod.AudioOut(sink_factory=lambda: sink))
        rx.volume = 1.0
        rx.set_mode("fm", 100_000_000)
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 24000))
            self.assertGreater(tone_level(sink.samples()[4800:], 1000.0), 0.15)
            self.assertEqual(rx.row_rate, demod.IN_RATE)
            n0 = len(sink.samples())
            rx.set_mode("am", 1_010_000)
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n0 + 60000, 12.0))
            am = sink.samples()[n0 + 30000:]                         # well after the switch
            self.assertGreater(tone_level(am, 1000.0), 0.3)          # index 0.5 AM tone, spike and offset handled
            self.assertEqual(rx.want()["mode"], "am")
            self.assertEqual(rx.want()["freq"], 1_010_000)           # the station
            self.assertEqual(devs[0].freq, 1_010_000 + OFF)          # the dongle sits 30 kHz above it
            self.assertEqual(devs[0].rate_calls, [demod.IN_RATE, 240_000])
            self.assertTrue(wait_for(lambda: rx.row_rate == 240_000))
            rx.set_mode("fm", 99_900_000)                            # and back: the wide rate again, no offset
            self.assertTrue(wait_for(lambda: devs[0].rate_calls[-1] == demod.IN_RATE))
            self.assertEqual(devs[0].freq, 99_900_000)
            with self.assertRaises(ValueError):
                rx.set_mode("dsb")
        finally:
            rx.stop()

    def test_sim_device_plays_an_am_band_and_a_fm_station(self):
        d = sim.SimDevice(realtime=False)
        d.set_sample_rate(240_000)
        d.set_center_freq(1_010_000 + OFF)
        w = demod.AM()
        a = np.concatenate([w.process(spectrum.iq_from_bytes(d.read(16384))) for _ in range(60)])
        self.assertGreater(tone_level(a, 1000.0), 0.2)               # the tuned station, despite the DC spike
        self.assertLess(tone_level(a, 600.0), 0.02)                  # its neighbour is filtered out
        d.set_sample_rate(960_000)
        d.set_center_freq(100_000_000)
        f = demod.WFM(in_rate=960_000)
        a = np.concatenate([f.process(spectrum.iq_from_bytes(d.read(65536))) for _ in range(40)])
        self.assertGreater(tone_level(a, 1000.0), 0.2)


if __name__ == "__main__":
    unittest.main()
