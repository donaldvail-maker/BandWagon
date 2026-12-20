"""The priority channel, the noise reduction and notch buttons, the weather alert banner and the CTCSS display, in
the real app (simulated dongle)."""
import json
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import sdr_main  # noqa: E402
from test_favs import FAVS_BTN, FAV0, FAV1, PRIORITY as PRIO_BTN, REMOVE  # noqa: E402
from test_ui import run_app, state  # noqa: E402

NR_BTN, NOTCH_BTN = "click:784:302", "click:708:302"
ALERT = "click:300:116"
TOR = "ZCZC-WXR-TOR-039173-039051+0030-3541614-KCLE/NWS-"


def write_state(d, **kw):
    with open(os.path.join(d, "state.json"), "w") as f:
        json.dump(kw, f)


class PriorityTests(unittest.TestCase):
    def test_pick_and_unpick_the_priority_favourite(self):
        with tempfile.TemporaryDirectory() as d:
            write_state(d, favs=[{"name": "a", "band": "fm", "freq": 99_000_000},
                                 {"name": "b", "band": "wx", "freq": 162_450_000}])
            r = run_app("%s %s %s" % (FAVS_BTN, PRIO_BTN, FAV1), d, seconds=6)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual(state(d)["prio"], {"band": "wx", "freq": 162_450_000, "mode": None})
            r = run_app("%s %s %s" % (FAVS_BTN, PRIO_BTN, FAV1), d, seconds=6)
            self.assertIsNone(state(d)["prio"])

    def test_a_busy_priority_channel_interrupts_the_scan(self):
        with tempfile.TemporaryDirectory() as d:     # scanning FM; WX3 (on the air in the simulator) is priority
            write_state(d, favs=[{"name": "WX three", "band": "wx", "freq": 162_450_000}],
                        prio={"band": "wx", "freq": 162_450_000})
            r = run_app("s", d, seconds=11)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("scan start band fm", r.stdout)
            self.assertIn("priority hold wx 162450000", r.stdout)

    def test_a_removed_favourite_stops_being_priority(self):
        with tempfile.TemporaryDirectory() as d:
            write_state(d, favs=[{"name": "a", "band": "wx", "freq": 162_450_000}],
                        prio={"band": "wx", "freq": 162_450_000})
            r = run_app("%s %s %s" % (FAVS_BTN, REMOVE, FAV0), d, seconds=6)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual((state(d)["favs"], state(d)["prio"]), ([], None))

    def test_a_priority_that_is_not_a_favourite_is_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            write_state(d, prio={"band": "wx", "freq": 162_450_000})
            self.assertIsNone(sdr_main.load_state(p)["prio"])


class CleanupButtonTests(unittest.TestCase):
    def test_nr_and_notch_on_am_are_saved(self):
        with tempfile.TemporaryDirectory() as d:
            write_state(d, band="am")
            r = run_app("%s %s" % (NR_BTN, NOTCH_BTN), d, seconds=6)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual((st["nr"], st["notch"]), (True, True))
            self.assertIn("nr True", r.stdout)

    def test_no_nr_button_on_fm(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app(NR_BTN, d, seconds=5)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertFalse(state(d)["nr"])


class AlertTests(unittest.TestCase):
    def test_banner_is_logged_and_closes_on_a_tap(self):
        with tempfile.TemporaryDirectory() as d:
            shot = os.path.join(d, "alert.png")
            r = run_app("", d, seconds=6, extra={"SDR_FAKE_ALERT": TOR, "SDR_SHOT": shot, "SDR_SHOT_AT": "4"})
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("ALERT TOR Tornado Warning WXR 039173 039051", r.stdout)
            self.assertTrue(os.path.exists(shot))
            with open(os.path.join(d, "alert.json")) as f:              # left for the launcher's status bar
                a = json.load(f)
            self.assertTrue(a["warning"])
            self.assertTrue(a["text"].startswith("TORNADO WARNING until "), a["text"])
            self.assertIn("2 areas  (NWS)", a["text"])
            self.assertGreater(a["expires"], time.time())
            r = run_app(ALERT, d, seconds=6, extra={"SDR_FAKE_ALERT": TOR})
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])


if __name__ == "__main__":
    unittest.main()
