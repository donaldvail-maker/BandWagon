"""US ham bands and CB: the SSB demodulator (USB / LSB), narrowband FM for ham and CB, the receiver's new modes, the
band tables, saved state, and the real app driven headless (HAM menu, band buttons, mode buttons, CB)."""
import os
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import demod  # noqa: E402
import receiver  # noqa: E402
import sdr_main  # noqa: E402
import spectrum  # noqa: E402
from test_audio import MemSink, wait_for, audio as audio_mod  # noqa: E402
from test_demod import tone_level  # noqa: E402
from test_ui import run_app, state  # noqa: E402
from test_wx import quantize, scene  # noqa: E402

RATE = 240_000
OFF = 30_000


def ssb_raw(seconds, dial, tones, noise=0.003, seed=3):
    """What the dongle sends when tuned OFF above `dial`: one carrier per (Hz from the dial, amplitude)."""
    n = int(RATE * seconds)
    t = np.arange(n) / RATE
    z = np.zeros(n, dtype=np.complex128)
    for hz, amp in tones:
        z += amp * np.exp(2j * np.pi * (hz - OFF) * t)
    r = np.random.RandomState(seed)
    z += noise * (r.randn(n) + 1j * r.randn(n))
    return quantize(z)


def run(dm, raw, center, station, chunk=16384):
    dm.tune(center, station)
    return np.concatenate([dm.process(spectrum.iq_from_bytes(raw[i:i + chunk])) for i in range(0, len(raw), chunk)])


class SsbTests(unittest.TestCase):
    DIAL = 14_200_000

    def test_usb_keeps_the_upper_side_and_rejects_the_lower(self):
        raw = ssb_raw(2.0, self.DIAL, [(1000.0, 0.2), (-700.0, 0.2)])
        a = run(demod.SSB(upper=True), raw, self.DIAL + OFF, self.DIAL)
        self.assertGreater(tone_level(a, 1000.0), 0.35)               # the AGC brings it near TARGET (0.5)
        self.assertLess(tone_level(a, 700.0), 0.01)                   # the other sideband is ~50 dB down

    def test_lsb_keeps_the_lower_side_and_rejects_the_upper(self):
        raw = ssb_raw(2.0, self.DIAL, [(1000.0, 0.2), (-700.0, 0.2)])
        a = run(demod.SSB(upper=False), raw, self.DIAL + OFF, self.DIAL)
        self.assertGreater(tone_level(a, 700.0), 0.35)
        self.assertLess(tone_level(a, 1000.0), 0.01)

    def test_the_voice_band_edges_pass_and_the_dc_spike_does_not(self):
        raw = ssb_raw(2.0, self.DIAL, [(500.0, 0.1), (2500.0, 0.1), (OFF, 0.4)])     # (OFF: the dongle's own spike)
        a = run(demod.SSB(upper=True), raw, self.DIAL + OFF, self.DIAL)
        lo, hi = tone_level(a, 500.0), tone_level(a, 2500.0)
        self.assertGreater(lo, 0.15)
        self.assertGreater(hi, 0.15)
        self.assertLess(abs(20 * np.log10(lo / hi)), 3.0)             # flat to within 3 dB across the voice band
        self.assertLess(abs(float(np.mean(a[4800:]))), 0.01)          # no DC left from the spike

    def test_blocks_of_any_size_give_the_same_audio(self):
        raw = ssb_raw(1.0, self.DIAL, [(1000.0, 0.2)])
        a = run(demod.SSB(upper=True), raw, self.DIAL + OFF, self.DIAL, chunk=16384)
        b = run(demod.SSB(upper=True), raw, self.DIAL + OFF, self.DIAL, chunk=6000)
        n = min(len(a), len(b))
        self.assertGreater(n, 40000)
        self.assertLess(float(np.abs(a[9600:n] - b[9600:n]).max()), 0.02)        # after the filters have settled


class NarrowFmTests(unittest.TestCase):
    def nbfm(self, **kw):
        return demod.NBFM(in_rate=RATE, shift_hz=OFF, remove_dc=False, **kw)

    def test_cb_fm_full_scale_is_2_khz_and_the_next_channel_is_rejected(self):
        ch19, ch20 = sdr_main.CB_CHANNELS[18], sdr_main.CB_CHANNELS[19]          # 10 kHz apart
        c = ch19 + OFF
        raw = quantize(scene(int(RATE * 2), 0, [(ch19, 0.2, ((1000.0, 1200.0),)), (ch20, 0.2, ((600.0, 1500.0),))],
                             rate=RATE, center=c))
        dm = self.nbfm(deviation=2_000, cutoff=5_000, transition=3_500, audio_cutoff=3_000)
        a = run(dm, raw, c, ch19)
        self.assertAlmostEqual(tone_level(a, 1000.0), 0.6, delta=0.06)            # 1.2 kHz of a 2 kHz full scale
        self.assertLess(tone_level(a, 600.0), 0.03)

    def test_ham_fm_full_scale_is_5_khz(self):
        f = 146_520_000
        raw = quantize(scene(int(RATE * 2), 0, [(f, 0.2, ((1000.0, 3000.0),))], rate=RATE, center=f + OFF))
        a = run(self.nbfm(deviation=5_000, cutoff=8_000, transition=4_000, audio_cutoff=3_000), raw, f + OFF, f)
        self.assertAlmostEqual(tone_level(a, 1000.0), 0.6, delta=0.06)

    def test_weather_defaults_are_unchanged(self):
        d = demod.NBFM()
        want = demod.lowpass(int(3.3 * RATE / 7000) | 1, 12_000, RATE)
        self.assertTrue(np.array_equal(d.stage.H.ravel()[:len(want)], want))
        self.assertTrue(np.array_equal(d.audio_taps, demod.lowpass(97, 4_000, demod.OUT_RATE)))
        self.assertAlmostEqual(d.scale, demod.OUT_RATE / (2 * np.pi * 5000.0))


class FakeHamDevice:
    """Always plays an upper-sideband 1 kHz tone at the dial the app asked for (30 kHz below the center)."""
    tuner = "FAKE"

    def __init__(self):
        self.freq, self.srate, self.n, self.rate_calls = 0, 0, 0, []

    def set_sample_rate(self, hz):
        self.srate = int(hz)
        self.rate_calls.append(self.srate)

    def set_center_freq(self, hz):
        self.freq = int(hz)

    def reset_buffer(self): pass
    def set_gain_auto(self): pass
    def set_gain_db(self, db): pass
    def close(self): pass

    def read(self, nbytes):
        n = nbytes // 2
        t = (self.n + np.arange(n)) / self.srate
        self.n += n
        time.sleep(0.02)
        return quantize(0.2 * np.exp(2j * np.pi * (1000.0 - OFF) * t))


class ReceiverModeTests(unittest.TestCase):
    def test_new_modes_listen_at_240_ksps_30_khz_below_the_dongle(self):
        for m in ("nfm", "cbfm", "usb", "lsb", "am"):
            self.assertEqual(receiver.center_for(m, 14_200_000), 14_230_000)
        rx = receiver.Receiver(device_factory=lambda: None)
        for m in receiver.MODES:
            rx.set_mode(m, 14_200_000)
            self.assertEqual(rx.want()["mode"], m)
        self.assertEqual({rx.rates[m] for m in receiver.OFFSET_MODES}, {240_000})

    def test_usb_plays_through_the_receiver(self):
        sink, devs = MemSink(), []

        def factory():
            devs.append(FakeHamDevice())
            return devs[-1]
        rx = receiver.Receiver(rate=demod.IN_RATE, row_hz=20, device_factory=factory,
                               audio=audio_mod.AudioOut(sink_factory=lambda: sink))
        rx.volume = 1.0
        rx.set_mode("usb", 14_200_000)
        rx.start()
        try:
            self.assertTrue(wait_for(lambda: len(sink.samples()) > 60000, 12.0))
            self.assertGreater(tone_level(sink.samples()[24000:], 1000.0), 0.3)
            self.assertEqual(devs[0].freq, 14_230_000)
            self.assertEqual(devs[0].rate_calls, [240_000])
        finally:
            rx.stop()


class BandTableTests(unittest.TestCase):
    def test_ham_bands_are_the_us_bands_the_dongle_can_reach(self):
        self.assertEqual(len(sdr_main.HAM_BANDS), 16)
        for k, lab, lo, hi, f, m, s in sdr_main.HAM_BANDS:
            self.assertTrue(sdr_main.FMIN <= lo < f < hi <= sdr_main.FMAX, k)
            self.assertIn(m, sdr_main.HAM_MODES)
            self.assertIn(s, sdr_main.STEPS)
            self.assertTrue(sdr_main.is_ham(k))
        b = sdr_main.BANDS
        self.assertEqual((b["ham20"]["lo"], b["ham20"]["hi"]), (14_000_000, 14_350_000))
        self.assertEqual((b["ham2"]["lo"], b["ham2"]["hi"]), (144_000_000, 148_000_000))
        self.assertEqual((b["ham40"]["mode"], b["ham20"]["mode"], b["ham2"]["mode"]), ("lsb", "usb", "nfm"))
        self.assertFalse(sdr_main.is_ham("cb"))
        self.assertEqual(sdr_main.group_of("ham40"), "ham")

    def test_cb_is_the_40_us_channels_am_or_fm(self):
        ch = sdr_main.CB_CHANNELS
        self.assertEqual(len(set(ch)), 40)
        self.assertEqual((ch[0], ch[18], ch[22], ch[39]), (26_965_000, 27_185_000, 27_255_000, 27_405_000))
        b = sdr_main.BANDS["cb"]
        self.assertTrue(all(b["lo"] < f < b["hi"] for f in ch))
        self.assertEqual((b["modes"], b["mode"]), (("am", "cbfm", "usb", "lsb"), "am"))
        self.assertEqual(sdr_main.readout_text(27_185_000, "cb"), "CH19  27.185 MHz")
        self.assertEqual(sdr_main.readout_text(27_186_000, "cb"), "27.186000 MHz")
        self.assertEqual(sdr_main.parse_typed("19", "cb"), 27_185_000)
        self.assertEqual(sdr_main.parse_typed("27.19", "cb"), 27_190_000)
        self.assertEqual(sdr_main.parse_typed("14.2", "ham20"), 14_200_000)

    def test_saved_modes_and_ham_band_are_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            st = sdr_main.load_state(p)
            self.assertEqual(st["modes"]["cb"], "am")
            self.assertEqual(st["modes"]["ham20"], "usb")
            self.assertEqual(st["ham"], "ham20")
            import json
            with open(p, "w") as f:
                json.dump({"band": "ham40", "freq": 7_150_000, "step": 100, "modes": {"ham40": "usb", "cb": "x"}}, f)
            st = sdr_main.load_state(p)
            self.assertEqual((st["band"], st["freq"], st["step"]), ("ham40", 7_150_000, 100))
            self.assertEqual((st["modes"]["ham40"], st["modes"]["cb"]), ("usb", "am"))
            self.assertEqual(st["ham"], "ham40")
            self.assertEqual(sdr_main.rx_mode(st), "usb")
            self.assertEqual(sdr_main.rx_mode(st, "fm"), "fm")
            with open(p, "w") as f:
                json.dump({"ham": "fm", "modes": [1, 2]}, f)
            st = sdr_main.load_state(p)
            self.assertEqual((st["ham"], st["modes"]["ham2"]), ("ham20", "nfm"))


def btn(x, y):
    return "click:%d:%d" % (x, y)


CB_BTN, HAM_BTN, FM_BTN = btn(1099, 46), btn(1183, 46), btn(1099, 17)
HAM20, HAM2, CLOSE = btn(841, 187), btn(573, 279), btn(1138, 128)          # in the ham band menu
USB_BTN, LSB_BTN = btn(989, 112), btn(1057, 112)                          # ham mode buttons (USB LSB AM FM)
CB_AM, CB_FM = btn(989, 112), btn(1057, 112)                               # CB mode buttons (AM FM USB LSB)


class HamUiTests(unittest.TestCase):
    def test_ham_button_opens_the_menu_and_a_band_button_tunes_there(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s" % (HAM_BTN, HAM20), d, seconds=7)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["band"], st["freq"], st["step"], st["modes"]["ham20"]), ("ham20", 14_200_000, 1000, "usb"))
            self.assertIn("ham menu open", r.stdout)
            self.assertIn("band ham20 freq 14200000 mode usb", r.stdout)

    def test_mode_buttons_and_each_ham_band_remembers_its_place(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s right %s %s %s %s" % (HAM_BTN, HAM2, LSB_BTN, FM_BTN, HAM_BTN, HAM20), d, seconds=9)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual(st["band"], "ham20")
            self.assertEqual(st["bands"]["ham2"], {"freq": 146_525_000, "step": 5000})
            self.assertEqual(st["modes"]["ham2"], "lsb")
            self.assertIn("mode lsb band ham2", r.stdout)
            r = run_app("%s %s" % (HAM_BTN, HAM2), d, seconds=6)                    # back on 2 m: LSB again
            self.assertIn("band ham2 freq 146525000 mode lsb", r.stdout)
            run_app(USB_BTN, d, seconds=5)
            self.assertEqual(state(d)["modes"]["ham2"], "usb")

    def test_the_open_menu_ignores_plot_clicks_and_escape_closes_it_without_quitting(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s click:640:500 escape right" % HAM_BTN, d, seconds=7)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("ham menu closed", r.stdout)
            st = state(d)
            self.assertEqual((st["band"], st["freq"]), ("fm", 100_100_000))         # still running after Esc
            r = run_app("%s %s" % (HAM_BTN, CLOSE), d, seconds=6)
            self.assertIn("ham menu closed", r.stdout)
            self.assertEqual(state(d)["band"], "fm")

    def test_cb_button_fm_mode_and_channel_typing(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s f 9 RETURN" % (CB_BTN, CB_FM), d, seconds=8)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["band"], st["freq"], st["modes"]["cb"]), ("cb", 27_065_000, "cbfm"))
            run_app("%s f 2 7 . 1 8 6 RETURN" % CB_AM, d, seconds=8)
            st = state(d)
            self.assertEqual((st["freq"], st["modes"]["cb"]), (27_186_000, "am"))


if __name__ == "__main__":
    unittest.main()
