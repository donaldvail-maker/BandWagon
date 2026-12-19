import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdr"))
import sdr_tier  # noqa: E402


class TierTests(unittest.TestCase):
    def test_models(self):
        self.assertEqual(sdr_tier.tier_for_model("Raspberry Pi Zero 2 W Rev 1.0"), "light")
        self.assertEqual(sdr_tier.tier_for_model("Raspberry Pi 3 Model B Plus Rev 1.3"), "light")
        self.assertEqual(sdr_tier.tier_for_model("Raspberry Pi 4 Model B Rev 1.4"), "full")
        self.assertEqual(sdr_tier.tier_for_model("Raspberry Pi 400 Rev 1.0"), "full")
        self.assertEqual(sdr_tier.tier_for_model("Raspberry Pi 5 Model B Rev 1.0"), "full")
        self.assertEqual(sdr_tier.tier_for_model("Raspberry Pi 500 Rev 1.0"), "full")
        self.assertEqual(sdr_tier.tier_for_model("unknown"), "light")

    def test_override(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(sdr_tier.pick("Raspberry Pi 400 Rev 1.0", d), ("full", "auto"))
            with open(os.path.join(d, "settings.json"), "w") as f:
                json.dump({"tier": "light"}, f)
            self.assertEqual(sdr_tier.pick("Raspberry Pi 400 Rev 1.0", d), ("light", "override"))
            with open(os.path.join(d, "settings.json"), "w") as f:
                f.write("not json")
            self.assertEqual(sdr_tier.pick("Raspberry Pi 400 Rev 1.0", d), ("full", "auto"))


if __name__ == "__main__":
    unittest.main()
