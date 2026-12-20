"""Recordings: the recorder and player on their own, then Rec, auto-record on a scan stop and Play in the real app
(simulated dongle)."""
import json
import os
import sys
import tempfile
import unittest
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import activity  # noqa: E402
import recorder  # noqa: E402
from test_favs import FAVS_BTN, SCAN_FAVS, LOG_BTN  # noqa: E402
from test_ui import run_app, state  # noqa: E402

REC_BTN = "click:863:302"
LOG_AUTO = "click:975:128"
PLAY0 = "click:631:172"


def tone(seconds, rate=48000, hz=1000):
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * hz * t) * 10000).astype("<i2").tobytes()


class RecorderTests(unittest.TestCase):
    def test_a_recording_is_16k_wav_and_plays_back_at_48k(self):
        with tempfile.TemporaryDirectory() as d:
            r = recorder.Recorder(d)
            name = r.start("gmrs", 462_562_500, now=1_766_000_000)
            self.assertTrue(name.endswith("_gmrs_462562500.wav"))
            for _ in range(10):
                r.write(tone(0.1))
            self.assertEqual(r.stop(), (name, 1.0))
            self.assertIsNone(r.stop())
            with wave.open(os.path.join(d, name)) as w:
                self.assertEqual((w.getframerate(), w.getnchannels(), w.getnframes()), (16000, 1, 16000))
            p = recorder.Player(os.path.join(d, name))
            got = b""
            while True:
                b = p.read(4800)
                if b is None:
                    break
                got += b
            self.assertEqual(len(got) // 2, 48000)
            a = np.frombuffer(got, dtype="<i2")
            self.assertGreater(np.abs(a).max(), 8000)                   # the tone survived

    def test_stops_itself_at_the_length_limit(self):
        with tempfile.TemporaryDirectory() as d:
            r = recorder.Recorder(d, max_seconds=1)
            r.start("fm", 98_900_000)
            for _ in range(15):
                r.write(tone(0.1))
            self.assertFalse(r.active)

    def test_oldest_are_deleted_past_the_size_limit(self):
        with tempfile.TemporaryDirectory() as d:
            r = recorder.Recorder(d, max_bytes=50_000)
            for k in range(4):
                r.start("fm", 98_900_000 + k, now=1_766_000_000 + k)
                r.write(tone(1.0))                                      # 32 kB each
                r.stop()
            names = [n for n, _ in recorder.listing(d)]
            self.assertEqual(len(names), 1)
            self.assertTrue(names[0].endswith("98900003.wav"))          # the newest is kept

    def test_unwritable_folder_gives_none(self):
        with tempfile.TemporaryDirectory() as d:
            blocker = os.path.join(d, "file")
            open(blocker, "w").close()
            self.assertIsNone(recorder.Recorder(os.path.join(blocker, "sub")).start("fm", 1))


class AppTests(unittest.TestCase):
    def test_rec_button_saves_what_is_heard(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s a a a a a a a %s" % (REC_BTN, REC_BTN), d, seconds=9)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            files = recorder.listing(os.path.join(d, "recordings"))
            self.assertEqual(len(files), 1)
            self.assertTrue(files[0][0].endswith("_fm_100000000.wav"))
            with wave.open(os.path.join(d, "recordings", files[0][0])) as w:
                secs = w.getnframes() / 16000.0
                a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            self.assertGreater(secs, 1.5)
            self.assertGreater(np.abs(a).max(), 500)                    # sound, not silence
            self.assertIn("recording stopped", r.stdout)

    def test_scan_stop_is_recorded_and_plays_from_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                json.dump({"favs": [{"name": "WX three", "band": "wx", "freq": 162_450_000}]}, f)
            r = run_app("%s %s , . , . , . , . s %s %s" % (FAVS_BTN, SCAN_FAVS, LOG_BTN, PLAY0), d, seconds=12)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            got = activity.read(os.path.join(d, "activity.csv"))
            self.assertTrue(got[0]["rec"].endswith("_wx_162450000.wav"), got[0])
            self.assertTrue(os.path.exists(os.path.join(d, "recordings", got[0]["rec"])))
            self.assertIn("playback " + got[0]["rec"], r.stdout)

    def test_auto_record_can_be_turned_off(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                json.dump({"favs": [{"name": "WX three", "band": "wx", "freq": 162_450_000}]}, f)
            r = run_app("%s %s %s %s , . , . , . , . s" % (LOG_BTN, LOG_AUTO, FAVS_BTN, SCAN_FAVS), d, seconds=11)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertFalse(state(d)["autorec"])
            got = activity.read(os.path.join(d, "activity.csv"))
            self.assertEqual(got[0]["rec"], "")
            self.assertEqual(recorder.listing(os.path.join(d, "recordings")), [])


if __name__ == "__main__":
    unittest.main()
