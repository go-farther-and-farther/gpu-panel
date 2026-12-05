import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_panel


class LatestSampleTest(unittest.TestCase):
    def test_freshness_follows_sample_age_and_recovers_on_next_sample(self):
        handler = object.__new__(gpu_panel.Handler)
        handler.path = "/api/latest"
        now = time.time()
        sample = {"t": now - 25, "ts": "2000-01-01 00:00:00"}
        with (
            patch.object(gpu_panel, "_history", [sample]),
            patch.object(gpu_panel, "SAMPLE_INTERVAL", 2),
            patch.object(gpu_panel, "PANEL_TOKEN", ""),
            patch.object(handler, "_send") as send,
        ):
            handler.do_GET()
            stale = json.loads(send.call_args.args[1])
            self.assertTrue(stale.get("sample_stale"))
            self.assertGreaterEqual(stale["sample_age_s"], 25)

            sample["t"] = time.time()
            handler.do_GET()
            fresh = json.loads(send.call_args.args[1])
            self.assertIs(fresh.get("sample_stale"), False)
            self.assertNotIn("sample_age_s", sample)
