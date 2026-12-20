"""Favourites, the favourite scan and the activity log: the pieces on their own, then in the real app (simulated
dongle)."""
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
import activity  # noqa: E402
import scanner  # noqa: E402
import sdr_main  # noqa: E402
from test_ui import run_app, state  # noqa: E402

FAVS_BTN, CLOSE = "click:1015:75", "click:1138:128"
SAVE_HERE, SCAN_FAVS, PRIORITY, REMOVE = "click:633:128", "click:773:128", "click:903:128", "click:1023:128"
FAV0, FAV1 = "click:171:187", "click:305:187"
LOG_BTN, LOG0 = "click:942:302", "click:370:172"


class ActivityFileTests(unittest.TestCase):
    def test_entries_come_back_newest_first_and_the_file_stays_small(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "activity.csv")
            self.assertEqual(activity.read(p), [])
            for k in range(3):
                activity.append(p, {"t": 1000 + k, "band": "gmrs", "freq": 462_562_500 + k, "level": 12.5, "secs": 4})
            got = activity.read(p)
            self.assertEqual([g["freq"] for g in got], [462_562_502, 462_562_501, 462_562_500])
            self.assertEqual((got[0]["band"], got[0]["level"], got[0]["secs"]), ("gmrs", 12.5, 4.0))
            for k in range(3 * activity.KEEP):
                activity.append(p, {"t": 2000 + k, "band": "fm", "freq": 88_100_000, "level": 9, "secs": 1})
            self.assertLessEqual(len(activity.read(p, 10_000)), 2 * activity.KEEP)
            self.assertEqual(activity.read(p)[0]["t"], 2000 + 3 * activity.KEEP - 1)

    def test_a_broken_line_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "activity.csv")
            with open(p, "w") as f:
                f.write("junk\n1000,fm,88100000,9.0,3.0\n")
            self.assertEqual(len(activity.read(p)), 1)

    def test_times_are_short_today_and_dated_before(self):
        now = time.time()
        self.assertEqual(len(activity.when(now, now)), 5)                    # 14:05
        self.assertGreater(len(activity.when(now - 3 * 86400, now)), 5)       # Dec 16 14:05


class ListScanTests(unittest.TestCase):
    def test_waits_after_tuning_then_moves_on_from_a_quiet_one(self):
        ls = scanner.ListScan(3)
        ls.tuned(0.0)
        self.assertIsNone(ls.feed(30.0, 0.1))                                 # too soon: the dongle may still move
        self.assertEqual(ls.feed(0.0, 0.5), "next")
        self.assertEqual(ls.i, 1)
        self.assertIsNone(ls.feed(30.0, 0.6))                                 # not tuned() yet

    def test_stops_on_a_busy_one_and_goes_on_after_the_hang_time(self):
        ls = scanner.ListScan(2, start=1)
        ls.tuned(0.0)
        self.assertIsNone(ls.feed(20.0, 0.4))
        self.assertEqual(ls.feed(20.0, 0.45), "hold")
        self.assertIsNone(ls.feed(20.0, 5.0))
        self.assertIsNone(ls.feed(None, 6.0))
        self.assertEqual(ls.feed(None, 8.1), "next")
        self.assertEqual(ls.i, 0)                                             # round to the first


class SavedFavouritesTests(unittest.TestCase):
    def test_only_sensible_favourites_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            favs = [{"name": "Home GMRS", "band": "gmrs", "freq": 462_562_500, "mode": "nfm"},
                    {"name": "x" * 40, "band": "cb", "freq": 27_185_000, "mode": "bogus"},
                    {"name": "gone", "band": "nope", "freq": 1},
                    {"name": "far", "band": "fm", "freq": 5_000_000},
                    "junk"] + [{"name": "f%d" % k, "band": "fm", "freq": 98_000_000 + k} for k in range(30)]
            with open(p, "w") as f:
                json.dump({"favs": favs}, f)
            st = sdr_main.load_state(p)
            self.assertEqual(len(st["favs"]), sdr_main.FAV_MAX)
            self.assertEqual(st["favs"][0], {"name": "Home GMRS", "band": "gmrs", "freq": 462_562_500, "mode": "nfm"})
            self.assertEqual(st["favs"][1]["mode"], "am")                       # CB's first mode
            self.assertEqual(len(st["favs"][1]["name"]), sdr_main.FAV_NAME_MAX)
            self.assertIsNone(st["favs"][2]["mode"])                            # FM has no choice of mode


class AppTests(unittest.TestCase):
    def test_save_a_favourite_with_a_name_then_go_back_to_it(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_app("%s %s h o m e RETURN %s right right %s %s" % (FAVS_BTN, SAVE_HERE, CLOSE, FAVS_BTN, FAV0),
                        d, seconds=10)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            st = state(d)
            self.assertEqual(st["favs"], [{"name": "home", "band": "fm", "freq": 100_000_000, "mode": None}])
            self.assertEqual(st["freq"], 100_000_000)                           # back from 100.2 MHz
            self.assertIn("favourite home fm 100000000", r.stdout)

    def test_remove_a_favourite(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:
                json.dump({"favs": [{"name": "a", "band": "fm", "freq": 99_000_000},
                                    {"name": "b", "band": "fm", "freq": 101_000_000}]}, f)
            r = run_app("%s %s %s" % (FAVS_BTN, REMOVE, FAV0), d, seconds=7)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertEqual([f["name"] for f in state(d)["favs"]], ["b"])

    def test_favourite_scan_stops_on_the_busy_one_and_the_log_has_it(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w") as f:      # WX1 is quiet in the simulator, WX3 is on the air
                json.dump({"favs": [{"name": "WX one", "band": "wx", "freq": 162_400_000},
                                    {"name": "WX three", "band": "wx", "freq": 162_450_000}]}, f)
            r = run_app("%s %s , . , . , . , . s %s %s" % (FAVS_BTN, SCAN_FAVS, LOG_BTN, LOG0), d, seconds=12)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("favourite scan start 2", r.stdout)
            self.assertIn("favourite hold WX three 162450000", r.stdout)
            self.assertNotIn("favourite hold WX one", r.stdout)
            got = activity.read(os.path.join(d, "activity.csv"))
            self.assertEqual((got[0]["band"], got[0]["freq"]), ("wx", 162_450_000))
            self.assertGreater(got[0]["level"], 10)
            self.assertIn("from the log wx 162450000", r.stdout)


if __name__ == "__main__":
    unittest.main()
