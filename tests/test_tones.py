"""CTCSS and DCS: a tone or code made here, under voice-like audio and noise, is named correctly; plain audio is not
mistaken for one."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
import tones  # noqa: E402

RATE = 48_000


def voice(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    v = sum(0.12 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (420, 760, 1310, 2200))
    v *= 0.6 + 0.4 * np.sin(2 * np.pi * 3.1 * t)                 # syllables
    return v + 0.05 * rng.standard_normal(n)


def dcs_audio(code, n, invert=False, start=0.3):
    w = tones.dcs_word(code)
    bits = [(w >> k) & 1 for k in range(23)]
    t = np.arange(n) / RATE
    i = (t * tones.DCS_BAUD + start).astype(int) % 23
    nrz = np.array(bits)[i] * 2.0 - 1.0
    if invert:
        nrz = -nrz
    k = np.ones(120) / 120                                       # a radio's own low-pass, roughly
    return 0.15 * np.convolve(nrz, k, mode="same")


def bits_on_air(code, inv):
    w = tones.dcs_word(code)
    return [((w >> k) & 1) ^ inv for k in range(23)]


def same_on_air(label, code, inv):
    """True if the label names the same 23 bits (some rotation of them) as the code sent."""
    if not label.startswith("DCS "):
        return False
    got = bits_on_air(int(label[4:7], 8), int(label.endswith("I")))
    sent = bits_on_air(code, int(inv))
    return any(got == sent[r:] + sent[:r] for r in range(23))


def run(sig, block=1632):
    d = tones.ToneDetector()
    for i in range(0, len(sig), block):
        d.feed(sig[i:i + block].astype(np.float32))
    return d


class ToneTests(unittest.TestCase):
    def test_every_ctcss_tone(self):
        n = int(3.5 * RATE)
        t = np.arange(n) / RATE
        for f in tones.CTCSS:
            d = run(voice(n) + 0.1 * np.sin(2 * np.pi * f * t))
            self.assertEqual(d.code, "CTCSS %.1f Hz" % f)

    def test_dcs_codes_both_ways_up(self):
        n = int(4.0 * RATE)
        for code in (0o023, 0o114, 0o411, 0o754):
            d = run(voice(n, seed=code) + dcs_audio(code, n))
            self.assertEqual(d.code, "DCS %03o" % code)
            d = run(voice(n, seed=code) + dcs_audio(code, n, invert=True))
            self.assertTrue(same_on_air(d.code, code, True), d.code)

    def test_every_dcs_code_is_found_or_named_by_its_twin(self):
        n = int(3.5 * RATE)
        for code in tones.DCS_CODES:
            d = run(voice(n, seed=code) + dcs_audio(code, n))
            self.assertTrue(same_on_air(d.code, code, False), "%03o -> %s" % (code, d.code))

    def test_nothing_on_plain_voice_or_noise(self):
        n = int(5.0 * RATE)
        self.assertEqual(run(voice(n)).code, "")
        self.assertEqual(run(np.random.default_rng(9).standard_normal(n) * 0.3).code, "")

    def test_goes_away_when_the_tone_stops(self):
        n = int(3.0 * RATE)
        t = np.arange(n) / RATE
        d = run(np.concatenate([voice(n) + 0.1 * np.sin(2 * np.pi * 100.0 * t), voice(2 * n)]))
        self.assertEqual(d.code, "")

    def test_golay_words_pass_their_own_check(self):
        for code in tones.DCS_CODES:
            w = tones.dcs_word(code)
            self.assertEqual(w >> 12, tones.golay_parity(w & 0xFFF))
            self.assertLess(w, 1 << 23)
        self.assertEqual(len(tones.DCS_CODES), 104)


class AppTests(unittest.TestCase):
    def test_the_app_names_the_tone_on_gmrs_channel_1(self):
        import json
        import tempfile
        sys.path.insert(0, HERE)
        from test_ui import run_app
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                json.dump({"band": "gmrs", "bands": {"gmrs": {"freq": 462_562_500, "step": 12500}}}, f)
            r = run_app("", d, seconds=8)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("tone gmrs 462562500 CTCSS 100.0 Hz", r.stdout)


if __name__ == "__main__":
    unittest.main()
