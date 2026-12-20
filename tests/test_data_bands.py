"""The decoding bands: wireless sensors through rtl_433 (readings as text, the device table, the simulated thermometer
decoded end to end), and the APRS and SENS buttons in the app with the simulated dongle: packets and readings end up
in their log files, the 915 MHz button retunes, and the list replaces the waterfall."""
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sdr"))
sys.path.insert(0, HERE)
import sensors  # noqa: E402
import sim  # noqa: E402
from test_ui import run_app  # noqa: E402

APRS_BTN = "click:1135:17"
SENS_BTN = "click:1135:46"
S915_BTN = "click:1181:112"
HAVE_433 = shutil.which("rtl_433") is not None


class ReadingTests(unittest.TestCase):
    def test_readings_as_text(self):
        self.assertEqual(sensors.readings({"model": "Nexus-TH", "id": 90, "temperature_C": 21.5, "humidity": 48,
                                           "battery_ok": 1}), "70.7 F (21.5 C)   48 %")
        t = sensors.readings({"model": "Acurite-5n1", "temperature_F": 41.0, "wind_avg_km_h": 10.0,
                              "wind_dir_deg": 270, "rain_in": 0.25, "battery_ok": 0})
        self.assertEqual(t, "41.0 F   wind 6 mph 270 deg   rain 0.25 in   battery low")
        self.assertEqual(sensors.readings({"model": "Schrader", "pressure_kPa": 220.0, "temperature_C": 20}),
                         "68.0 F (20.0 C)   31.9 psi")
        self.assertEqual(sensors.readings({"model": "Doorbell", "id": 3, "button": "ring"}), "button ring")

    def test_device_table(self):
        s = sensors.Sensors()
        s.add({"model": "Nexus-TH", "id": 90, "channel": 1, "temperature_C": 21.5}, 433_920_000, now=100)
        s.add({"model": "Nexus-TH", "id": 90, "channel": 1, "temperature_C": 21.7}, 433_920_000, now=160)
        s.add({"model": "Acurite-Tower", "id": 7, "channel": "A", "temperature_C": 3.0}, 433_920_000, now=130)
        new = s.newest()
        self.assertEqual([d["model"] for d in new], ["Nexus-TH", "Acurite-Tower"])
        self.assertEqual(new[0]["count"], 2)
        self.assertIn("21.7 C", new[0]["text"])

    @unittest.skipUnless(HAVE_433, "rtl_433 is not installed")
    def test_the_simulated_thermometer_through_rtl_433(self):
        d = sim.SimDevice(realtime=False)
        d.set_sample_rate(sensors.RATE)
        d.set_center_freq(433_920_000)
        s = sensors.Sensors()
        self.assertTrue(s.ensure(sensors.RATE, 433_920_000))
        self.assertFalse(s.ensure(sensors.RATE, 433_920_000))           # already running there
        for _ in range(12):
            s.feed(d.read(sensors.RATE // 2))                # 3 s of radio
            import time
            time.sleep(0.05)
        s.stop()
        self.assertIn("Nexus-TH|90|1", s.devices)
        self.assertEqual(s.devices["Nexus-TH|90|1"]["text"], "70.7 F (21.5 C)   48 %")
        self.assertIsNone(s.proc)

    def test_every_read_is_whole_usb_packets(self):
        import receiver
        r = receiver.Receiver()
        for mode, rate in r.rates.items():
            self.assertEqual(r.block_for(rate) % 512, 0, mode)
        self.assertEqual(r.block_for(receiver.RATE_LIGHT) % 512, 0)

    def test_without_rtl_433_it_says_so(self):
        s = sensors.Sensors(exe="no-such-program-here")
        s.ensure(sensors.RATE, 433_920_000)
        s.feed(b"\x80" * 1000)
        self.assertEqual(s.status, "rtl_433 is not installed")
        self.assertIsNone(s.proc)


class AppTests(unittest.TestCase):
    def test_aprs_button_decodes_the_simulated_station(self):
        with tempfile.TemporaryDirectory() as d:
            shot = os.path.join(d, "aprs.png")
            r = run_app(APRS_BTN, d, extra={"SDR_SHOT": shot, "SDR_SHOT_AT": "8"}, seconds=9)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("band aprs freq 144390000 mode nfm", r.stdout)
            with open(os.path.join(d, "aprs.log")) as f:
                lines = f.read().splitlines()
            self.assertGreaterEqual(len(lines), 2)
            self.assertIn("N0CALL-9>APRS,WIDE1-1:!4903.50N/07201.75W>Simulated tracker", lines[0])
            self.assertTrue(os.path.exists(shot))

    @unittest.skipUnless(HAVE_433, "rtl_433 is not installed")
    def test_sens_button_and_915(self):
        with tempfile.TemporaryDirectory() as d:
            shot = os.path.join(d, "sens.png")
            inject = SENS_BTN + " " + " ".join(["click:5:5"] * 12) + " " + S915_BTN    # (5, 5): nothing there,
            # only a pause of 0.4 s each
            r = run_app(inject, d, extra={"SDR_SHOT": shot, "SDR_SHOT_AT": "7"}, seconds=13)
            self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
            self.assertIn("band sens freq 433920000 mode ism", r.stdout)
            self.assertIn("sensors on 915000000", r.stdout)
            with open(os.path.join(d, "sensors.log")) as f:
                msgs = [json.loads(ln.split(" ", 1)[1]) for ln in f.read().splitlines()]
            self.assertTrue(any(m["model"] == "Nexus-TH" and m["temperature_C"] == 21.5 for m in msgs))
            self.assertTrue(any(abs(m.get("freq", 0) - 433.96) < 0.05 for m in msgs))
            # the 915 button: rtl_433 starts again on 915 MHz (there it expects FSK sensors, so the simulated
            # on-off thermometer is not decoded: that is rtl_433's own choice for that band)
            self.assertIn("rtl_433 started on 433920000", r.stdout)
            self.assertIn("rtl_433 started on 915000000", r.stdout)
            self.assertNotIn("rtl_433", " ".join(ln for ln in r.stdout.splitlines() if "Traceback" in ln))
            self.assertTrue(os.path.exists(shot))


if __name__ == "__main__":
    unittest.main()
