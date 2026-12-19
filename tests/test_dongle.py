import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import dongle  # noqa: E402


def add(root, name, vid, pid, manufacturer="", product="", serial=""):
    d = os.path.join(root, name)
    os.makedirs(d)
    for fn, val in (("idVendor", vid), ("idProduct", pid), ("manufacturer", manufacturer),
                    ("product", product), ("serial", serial)):
        if val:
            with open(os.path.join(d, fn), "w") as f:
                f.write(val + "\n")


class DongleTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_model_names(self):
        self.assertEqual(dongle.model_name("RTLSDRBlog", "Blog V4"), "RTL-SDR Blog V4")
        self.assertEqual(dongle.model_name("RTLSDRBlog", "Blog V3"), "RTL-SDR Blog V3")
        self.assertEqual(dongle.model_name("RTLSDRBlog", "Something"), "RTL-SDR Blog (version unknown)")
        self.assertEqual(dongle.model_name("Generic", "RTL2838UHIDIR"), "Generic RTL-SDR")
        self.assertEqual(dongle.model_name("", ""), "Generic RTL-SDR")

    def test_scan_finds_only_rtl(self):
        add(self.root, "1-1", "1d6b", "0002", "Linux", "root hub")
        add(self.root, "1-1.1", "0bda", "2838", "RTLSDRBlog", "Blog V4", "00000001")
        add(self.root, "1-1.2", "239a", "8029", "Adafruit", "RAK4631")
        found = dongle.scan(self.root)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].model, "RTL-SDR Blog V4")
        self.assertEqual(found[0].serial, "00000001")

    def test_scan_accepts_both_ids_and_missing_strings(self):
        add(self.root, "1-2", "0bda", "2832", "", "", "")
        add(self.root, "1-3", "0BDA", "2838", "RTLSDRBlog", "Blog V3", "7")
        found = dongle.scan(self.root)
        self.assertEqual([d.model for d in found], ["Generic RTL-SDR", "RTL-SDR Blog V3"])

    def test_scan_missing_folder_is_empty(self):
        self.assertEqual(dongle.scan(os.path.join(self.root, "nope")), [])

    def test_watcher_events(self):
        w = dongle.Watcher(self.root)
        self.assertEqual(w.poll(), ([], None))                       # nothing yet, no event
        add(self.root, "1-1", "0bda", "2838", "RTLSDRBlog", "Blog V4", "1")
        ds, ev = w.poll()
        self.assertEqual((len(ds), ev), (1, "plugged"))
        self.assertEqual(w.poll()[1], None)                          # unchanged
        shutil.rmtree(os.path.join(self.root, "1-1"))
        self.assertEqual(w.poll(), ([], "unplugged"))
        self.assertEqual(w.poll()[1], None)

    def test_watcher_reports_dongle_already_present_on_first_poll(self):
        add(self.root, "1-1", "0bda", "2838", "RTLSDRBlog", "Blog V4", "1")
        self.assertEqual(dongle.Watcher(self.root).poll()[1], "plugged")

    def test_watcher_swap_between_polls(self):
        add(self.root, "1-1", "0bda", "2838", "RTLSDRBlog", "Blog V4", "1")
        w = dongle.Watcher(self.root)
        w.poll()
        shutil.rmtree(os.path.join(self.root, "1-1"))
        add(self.root, "1-1", "0bda", "2838", "RTLSDRBlog", "Blog V3", "2")
        ds, ev = w.poll()
        self.assertEqual((ds[0].model, ev), ("RTL-SDR Blog V3", "changed"))


if __name__ == "__main__":
    unittest.main()


class ReservedTests(unittest.TestCase):
    """The ADS-B decoder reserves its stick by serial; the SDR app must not see it."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        add(self.root, "1-1.1", "0bda", "2838", "RTLSDRBlog", "Blog V4", "00000001")
        add(self.root, "1-1.2", "0bda", "2832", "Realtek", "RTL2832U", "00001090")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_reserved_file(self):
        p = os.path.join(self.root, "reserved")
        self.assertEqual(dongle.reserved_serials(p), set())          # missing file
        with open(p, "w") as f:
            f.write("# wingspy\n00001090\n\n")
        self.assertEqual(dongle.reserved_serials(p), {"00001090"})

    def test_scan_skips_reserved(self):
        found = dongle.scan(self.root, reserved={"00001090"})
        self.assertEqual([d.serial for d in found], ["00000001"])
        self.assertEqual(len(dongle.scan(self.root, reserved=())), 2)

    def test_find_index_skips_reserved(self):
        import rtlsdr
        devs = [("Realtek", "RTL2832U", "00001090"), ("RTLSDRBlog", "Blog V4", "00000001")]
        old = rtlsdr.count, rtlsdr.device_strings
        rtlsdr.count, rtlsdr.device_strings = (lambda: len(devs)), (lambda i: devs[i])
        try:
            self.assertEqual(rtlsdr.find_index(reserved={"00001090"}), 1)
            self.assertEqual(rtlsdr.find_index(reserved=set()), 0)
            self.assertEqual(rtlsdr.find_index("00001090", reserved={"00001090"}), 0)   # asked for by name
            self.assertIsNone(rtlsdr.find_index(reserved={"00001090", "00000001"}))
        finally:
            rtlsdr.count, rtlsdr.device_strings = old
