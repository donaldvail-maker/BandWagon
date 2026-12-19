"""Weather radio (NOAA Weather Radio, narrowband FM): the demodulator, the shared mixer, channel switching in the
receiver, the channel-level maths behind the Scan button, and the simulator's weather scene."""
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
from test_audio import MemSink, wait_for, audio as audio_mod  # noqa: E402
from test_demod import tone_level  # noqa: E402

RATE = demod.NBFM.RATE
CENTER = receiver.WX_CENTER
CH = [162_400_000 + 25_000 * i for i in range(7)]                    # WX1 .. WX7


def quantize(z):
    out = np.empty(2 * len(z), dtype=np.uint8)
    out[0::2] = np.clip(np.round(z.real * 127.5 + 127.5), 0, 255)
    out[1::2] = np.clip(np.round(z.imag * 127.5 + 127.5), 0, 255)
    return out.tobytes()


def scene(n, t0, stations, dc=0.0, noise=0.0, seed=1, rate=RATE, center=CENTER):
    """n samples starting at sample t0 of narrowband-FM stations as the dongle sees them. stations = (channel Hz,
    amplitude, ((tone Hz, deviation Hz), ...)); dc is the dongle's own DC offset."""
    t = (t0 + np.arange(n)) / rate
    z = np.full(n, dc, dtype=np.complex128)
    for hz, amp, tones in stations:
        ph = 2 * np.pi * (hz - center) * t - sum(dev / f * np.cos(2 * np.pi * f * t) for f, dev in tones)
        z += amp * np.exp(1j * ph)
    if noise:
        r = np.random.RandomState(seed)
        z += noise * (r.randn(n) + 1j * r.randn(n)) / np.sqrt(2)
    return z


def raw_scene(seconds, stations, **kw):
    return quantize(scene(int(RATE * seconds), 0, stations, **kw))


def run_wx(raw, chunk_bytes, station, center=CENTER, **kw):
    d = demod.NBFM(in_rate=RATE, **kw)
    d.tune(center, station)
    parts = [d.process(spectrum.iq_from_bytes(raw[i:i + chunk_bytes])) for i in range(0, len(raw), chunk_bytes)]
    return np.concatenate(parts), d


ONE_KHZ = ((1000.0, 3000.0),)               # a 1 kHz tone at +-3 kHz deviation: 0.6 of the +-5 kHz full scale


class NbfmDemodTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(RATE, 240_000)
        self.assertEqual(CENTER, 162_487_500)
        self.assertEqual(receiver.WX_RATE, RATE)
        # every channel fits in the view, and the center is in the gap between WX4 and WX5, 12.5 kHz from both
        self.assertTrue(all(abs(c - CENTER) < RATE / 2 - 25_000 for c in CH))
        self.assertEqual(min(abs(c - CENTER) for c in CH), 12_500)

    def test_recovers_the_tone_at_the_deviation_level(self):
        raw = raw_scene(1.5, [(CH[2], 0.3, ONE_KHZ)], dc=0.25)           # WX3, with the dongle's DC offset
        audio, _ = run_wx(raw, 16384, CH[2])
        self.assertAlmostEqual(len(audio), 72000, delta=100)
        self.assertAlmostEqual(tone_level(audio, 1000.0), 0.6, delta=0.04)
        for other in (500.0, 2000.0, 3000.0):
            self.assertLess(tone_level(audio, other), 0.03)

    def test_every_channel_decodes_with_the_dc_offset_present(self):
        for i, hz in enumerate(CH):
            raw = raw_scene(1.2, [(hz, 0.3, ONE_KHZ)], dc=0.3)
            audio, _ = run_wx(raw, 16384, hz)
            self.assertAlmostEqual(tone_level(audio, 1000.0), 0.6, delta=0.05, msg="WX%d" % (i + 1))

    def test_dc_offset_removal_matters_for_a_weak_channel_next_to_the_center(self):
        """WX5 is 12.5 kHz from the center, where the DC offset sits. The offset is stronger than a weak station and
        would capture the discriminator; subtracting it first lets the station through."""
        raw = raw_scene(1.5, [(CH[4], 0.05, ONE_KHZ)], dc=0.3, noise=0.005)
        good, _ = run_wx(raw, 16384, CH[4])
        bad, _ = run_wx(raw, 16384, CH[4], remove_dc=False)
        self.assertAlmostEqual(tone_level(good, 1000.0), 0.6, delta=0.06)
        self.assertLess(tone_level(bad, 1000.0), 0.3)

    def test_adjacent_channels_25_khz_away_are_rejected(self):
        """WX4 with 1 kHz, its neighbours WX3 (440 Hz) and WX5 (600 Hz) just as strong: at least 40 dB down."""
        raw = raw_scene(1.5, [(CH[3], 0.3, ONE_KHZ), (CH[4], 0.3, ((600.0, 3000.0),)),
                              (CH[2], 0.3, ((440.0, 3000.0),))], dc=0.2)
        audio, _ = run_wx(raw, 16384, CH[3])
        wanted = tone_level(audio, 1000.0)
        self.assertGreater(wanted, 0.5)
        for tone in (600.0, 440.0):
            leak = tone_level(audio, tone)
            self.assertLess(leak, wanted / 100.0, "%d Hz leaks only %.1f dB down" % (tone, 20 * np.log10(wanted / max(leak, 1e-9))))

    def test_one_view_two_channels_tune_picks_either(self):
        raw = raw_scene(1.5, [(CH[2], 0.3, ONE_KHZ), (CH[6], 0.3, ((600.0, 3000.0),))], dc=0.25)
        d = demod.NBFM()
        for ch, here, other in ((2, 1000.0, 600.0), (6, 600.0, 1000.0), (2, 1000.0, 600.0)):
            d.reset()
            d.tune(CENTER, CH[ch])                                  # one demodulator, the channel changes
            audio = np.concatenate([d.process(spectrum.iq_from_bytes(raw[i:i + 16384]))
                                    for i in range(0, len(raw), 16384)])
            self.assertAlmostEqual(tone_level(audio, here), 0.6, delta=0.05, msg="WX%d" % (ch + 1))
            self.assertLess(tone_level(audio, other), 0.02, msg="WX%d" % (ch + 1))

    def test_chunking_is_seamless_and_chunk_size_does_not_matter(self):
        raw = raw_scene(1.2, [(CH[5], 0.3, ONE_KHZ)], dc=0.25)
        a, _ = run_wx(raw, 16384, CH[5])
        b, _ = run_wx(raw, 7002, CH[5])                              # odd sizes: the shift pattern must carry on
        n = min(len(a), len(b))
        self.assertLess(np.max(np.abs(a[4800:n] - b[4800:n])), 0.03)
        self.assertLess(np.max(np.abs(np.diff(a[4800:]))), 0.25)      # no clicks at block boundaries

    def test_a_mistuned_carrier_leaves_no_dc_in_the_audio(self):
        """An uncorrected dongle can be a few kHz off: the discriminator then carries a constant offset."""
        raw = raw_scene(2.5, [(CH[3] + 1500.0, 0.3, ONE_KHZ)], dc=0.2)
        audio, _ = run_wx(raw, 16384, CH[3])
        self.assertAlmostEqual(tone_level(audio, 1000.0), 0.6, delta=0.07)
        self.assertLess(abs(float(audio[48000:].mean())), 0.03)       # the slow tracker has removed 1.5/5 = 0.3

    def test_power_reading(self):
        raw = raw_scene(0.8, [(CH[3], 0.3, ())], dc=0.2)              # an unmodulated carrier of amplitude 0.3
        _, d = run_wx(raw, 16384, CH[3])
        self.assertAlmostEqual(d.power_db, 20 * np.log10(0.3), delta=1.0)

    def test_noise_only_stays_finite_and_bounded(self):
        raw = raw_scene(1.0, [], noise=0.1, dc=0.2)
        audio, d = run_wx(raw, 16384, CH[4])
        self.assertTrue(np.all(np.isfinite(audio)))
        self.assertLess(np.abs(audio).max(), 5.0)                     # pi radians per sample is the discriminator's limit
        self.assertEqual(len(demod.to_pcm16(audio, 1.0)), 2 * len(audio))
        self.assertEqual(len(d.process(np.zeros(0, dtype=np.complex64))), 0)

    def test_the_other_demodulators_accept_tune_too(self):
        demod.WFM().tune(100_000_000, 100_000_000)                    # a no-op
        am = demod.AM()
        am.tune(1_040_000, 1_010_000)
        self.assertEqual(am.offset, 30_000)                           # the same 30 kHz the receiver always uses
        am.tune(1_010_000, 1_010_000)
        self.assertEqual(am.offset, 0)


class MixerTests(unittest.TestCase):
    def check(self, shift, rate=RATE):
        n = 20000
        x = (np.random.RandomState(5).randn(n) + 1j * np.random.RandomState(6).randn(n)).astype(np.complex64)
        want = x * np.exp(2j * np.pi * shift * np.arange(n) / rate).astype(np.complex64)
        m = demod.Mixer(rate, shift)
        got = np.concatenate([m.process(x[i:i + 3333]) for i in range(0, n, 3333)])      # odd chunks
        self.assertLess(np.max(np.abs(got - want)), 2e-3, shift)
        return m

    def test_table_path_for_the_weather_shifts(self):
        for off in (-87_500, -62_500, -37_500, -12_500, 12_500, 37_500, 62_500, 30_000, 0):
            m = self.check(off)
            if off:
                self.assertIsNotNone(m.table)
                self.assertLessEqual(m.period, 96)                      # 240000 / gcd(240000, shift)

    def test_direct_path_for_an_odd_shift_with_a_long_period(self):
        m = self.check(1)                                                # 1 Hz at 240 ksps: a 240000-sample period
        self.assertIsNone(m.table)
        self.check(-7)

    def test_set_shift_restarts_the_phase_and_ignores_no_change(self):
        m = demod.Mixer(RATE, 12_500)
        m.process(np.ones(10, dtype=np.complex64))
        self.assertEqual(m.idx, 10)
        m.set_shift(12_500)
        self.assertEqual(m.idx, 10)                                      # unchanged shift: carry on
        m.set_shift(-12_500)
        self.assertEqual(m.idx, 0)
        self.assertEqual(m.shift, -12_500)


class FakeWxDevice:
    """A dongle that sees WX3 (1 kHz) and WX7 (600 Hz) relative to wherever it is tuned, plus a DC offset, and
    remembers every rate and tuning it was given."""
    tuner = "FAKE"

    def __init__(self):
        self.n, self.freq, self.srate = 0, 100_000_000, demod.IN_RATE
        self.rate_calls, self.center_calls = [], []

    def set_sample_rate(self, hz):
        self.srate = hz
        self.rate_calls.append(hz)

    def set_center_freq(self, hz):
        self.freq = hz
        self.center_calls.append(hz)

    def reset_buffer(self): pass
    def set_gain_auto(self): pass
    def set_gain_db(self, db): pass
    def close(self): pass

    def read(self, nbytes):
        n = nbytes // 2
        z = scene(n, self.n, [(CH[2], 0.3, ONE_KHZ), (CH[6], 0.3, ((600.0, 3000.0),))], dc=0.25,
                  rate=self.srate, center=self.freq)
        self.n += n
        time.sleep(0.02)
        return quantize(z)


class WxReceiverTests(unittest.TestCase):
    def test_center_for(self):
        self.assertEqual(receiver.center_for("fm", 100_000_000), 100_000_000)
        self.assertEqual(receiver.center_for("am", 1_010_000), 1_010_000 + 30_000)
        for hz in CH:
            self.assertEqual(receiver.center_for("wx", hz), CENTER)

    def test_channels_switch_without_retuning_the_dongle(self):
        sink, devs = MemSink(), []

        def factory():
            devs.append(FakeWxDevice())
            return devs[-1]
        rx = receiver.Receiver(rate=demod.IN_RATE, row_hz=20, device_factory=factory,
                               audio=audio_mod.AudioOut(sink_factory=lambda: sink))
        rx.volume = 1.0
        rx.set_mode("wx", CH[2])
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 60000, 12.0))
            self.assertAlmostEqual(tone_level(sink.samples()[24000:], 1000.0), 0.6, delta=0.06)          # WX3
            self.assertEqual(devs[0].center_calls, [CENTER])
            self.assertEqual(devs[0].rate_calls, [RATE])
            self.assertEqual(rx.want()["freq"], CH[2])
            self.assertTrue(wait_for(lambda: rx.row_rate == RATE))
            n0 = len(sink.samples())
            rx.set_freq(CH[6])                                       # WX7: only the digital shift changes
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n0 + 90000, 12.0))
            seg = sink.samples()[n0 + 48000:n0 + 96000]                # a second, well after the switch
            self.assertAlmostEqual(tone_level(seg, 600.0), 0.6, delta=0.06)
            self.assertLess(tone_level(seg, 1000.0), 0.03)
            self.assertEqual(devs[0].center_calls, [CENTER], "changing channel must not retune the dongle")
            rows = rx.take_rows()
            self.assertTrue(rows and all(c == CENTER for c, _ in rows))
            n1 = len(sink.samples())
            rx.set_mode("fm", 99_900_000)                            # and out of the weather band: wide rate, retuned
            self.assertTrue(wait_for(lambda: devs[0].center_calls[-1] == 99_900_000))
            self.assertEqual(devs[0].rate_calls, [RATE, demod.IN_RATE])
            self.assertTrue(wait_for(lambda: len(sink.samples()) > n1 + 4800, 8.0))
        finally:
            rx.stop()

    def test_the_weather_mode_is_accepted_and_junk_is_not(self):
        rx = receiver.Receiver(device_factory=lambda: None)
        rx.set_mode("wx", CH[0])
        self.assertEqual((rx.want()["mode"], rx.want()["freq"]), ("wx", CH[0]))
        with self.assertRaises(ValueError):
            rx.set_mode("usb")


class ChannelLevelTests(unittest.TestCase):
    def levels(self, stations, dc=0.25, noise=0.01, seconds=1.5):
        iq = spectrum.iq_from_bytes(quantize(scene(int(RATE * seconds), 0, stations, dc=dc, noise=noise)))
        row = spectrum.Spectrum(1024).power_db(iq)
        return spectrum.channel_levels(row, CENTER, RATE, CH)

    def test_the_busy_channels_stand_out_and_the_empty_ones_do_not(self):
        lv, noise = self.levels([(CH[2], 0.3, ONE_KHZ), (CH[6], 0.1, ((600.0, 3000.0),))])
        self.assertEqual(int(np.argmax(lv)), 2)
        self.assertGreater(lv[2], lv[6] + 5)
        self.assertGreater(lv[6], 15)
        for i in (0, 1, 3, 4, 5):
            self.assertLess(lv[i], 3.0, "WX%d" % (i + 1))
        self.assertLess(noise, -30)

    def test_no_signal_is_no_signal_even_with_a_strong_dc_spike(self):
        lv, _ = self.levels([], dc=0.4)                               # the spike is 12.5 kHz from WX4 and WX5
        self.assertTrue(all(v < 3.0 for v in lv), lv)

    def test_a_channel_filled_all_seven_ways_still_has_a_noise_floor(self):
        lv, _ = self.levels([(hz, 0.2, ((1000.0 + 100 * i, 3000.0),)) for i, hz in enumerate(CH)], dc=0.0)
        self.assertTrue(all(v > 15 for v in lv), lv)

    def test_a_row_of_the_wrong_length_or_far_channels_do_not_crash(self):
        lv, _ = spectrum.channel_levels(np.full(64, -60.0), CENTER, RATE, [CENTER + 5_000_000])
        self.assertEqual(lv, [-999.0])


class SimWeatherTests(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual([sim.kind_of(f) for f in (1_010_000, 100_000_000, CENTER, 162_550_000, 163_500_000)],
                         ["am", "fm", "wx", "wx", "fm"])

    def test_the_weather_scene_has_two_channels_and_loops_seamlessly(self):
        d = sim.SimDevice(realtime=False)
        d.set_sample_rate(RATE)
        d.set_center_freq(CENTER)
        raw = b"".join(d.read(16384) for _ in range(40))                 # 40 x 4096 samples: crosses the 1 s loop point
        for ch, tone, level in ((2, 1000.0, 0.48), (6, 600.0, 0.60)):
            a, _ = run_wx(raw, 16384, CH[ch])
            self.assertAlmostEqual(tone_level(a, tone), level, delta=0.05, msg="WX%d" % (ch + 1))
            self.assertLess(np.max(np.abs(np.diff(a[4800:]))), 0.5)
        a, _ = run_wx(raw, 16384, CH[2])
        self.assertAlmostEqual(tone_level(a, 440.0), 0.24, delta=0.04)
        a, _ = run_wx(raw, 16384, CH[0])                                  # an empty channel
        self.assertLess(tone_level(a, 1000.0), 0.03)
        iq = spectrum.iq_from_bytes(raw)
        lv, _ = spectrum.channel_levels(spectrum.Spectrum(1024).power_db(iq), CENTER, RATE, CH)
        self.assertEqual(int(np.argmax(lv)), 2)


if __name__ == "__main__":
    unittest.main()
