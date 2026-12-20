"""Weather alerts: a SAME header sent the way a NOAA station sends it (three times, with noise and the station's voice
around it) is read correctly once; the end-of-message is noticed; noise and speech give nothing."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
import same  # noqa: E402

RATE = 48_000
HDR = "ZCZC-WXR-TOR-039173-039051+0030-3541614-KCLE/NWS-"


def burst_train(text, noise=0.15, seed=0, gap_s=1.0, times=3, lead_s=1.5):
    rng = np.random.default_rng(seed)
    parts = [np.zeros(int(lead_s * RATE))]
    for k in range(times):
        parts.append(0.5 * same.afsk(text, phase=k))
        parts.append(np.zeros(int(gap_s * RATE)))
    parts.append(np.zeros(int(2.5 * RATE)))
    x = np.concatenate(parts)
    return (x + noise * rng.standard_normal(len(x))).astype(np.float32)


def run(dec, x, block=1632):
    for i in range(0, len(x), block):
        dec.feed(x[i:i + block])


class SameTests(unittest.TestCase):
    def test_a_tornado_warning_is_read_once(self):
        d = same.SameDecoder()
        run(d, burst_train(HDR))
        self.assertEqual(len(d.alerts), 1)
        a = d.latest
        self.assertEqual((a["event"], a["event_name"], a["org_name"]), ("TOR", "Tornado Warning",
                                                                        "National Weather Service"))
        self.assertEqual(a["areas"], ["039173", "039051"])
        self.assertEqual((a["hours"], a["minutes"], a["day"], a["hhmm"], a["sender"]), (0, 30, 354, "1614",
                                                                                        "KCLE/NWS"))
        self.assertTrue(a["warning"])
        self.assertFalse(a["test"])

    def test_weekly_test_and_end_of_message(self):
        d = same.SameDecoder()
        run(d, burst_train("ZCZC-WXR-RWT-039173+0015-3541700-KCLE/NWS-", seed=2))
        self.assertTrue(d.latest["test"])
        self.assertEqual(d.ended, 0.0)
        run(d, burst_train("NNNN", seed=3))
        self.assertGreater(d.ended, 0.0)

    def test_noisy_but_readable(self):
        d = same.SameDecoder()
        run(d, burst_train(HDR, noise=0.35, seed=5), block=2048)
        self.assertEqual(d.latest["event"], "TOR")

    def test_nothing_from_noise_or_speech(self):
        rng = np.random.default_rng(7)
        t = np.arange(12 * RATE) / RATE
        talk = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (300, 1560, 2080, 2500))
        talk *= (np.sin(2 * np.pi * 3 * t) > 0)
        d = same.SameDecoder()
        run(d, (talk + 0.2 * rng.standard_normal(len(t))).astype(np.float32))
        self.assertEqual((d.alerts, d.ended), ([], 0.0))

    def test_header_parsing(self):
        self.assertIsNone(same.describe("ZCZC-WXR-TOR-03917"))
        self.assertIsNone(same.describe("garbage"))
        a = same.describe("ZCZC-CIV-CEM-000000+0100-0011200-ABCD    -junk")
        self.assertEqual((a["event_name"], a["org_name"], a["sender"]), ("Civil Emergency Message",
                                                                       "Civil authorities", "ABCD"))


if __name__ == "__main__":
    unittest.main()
