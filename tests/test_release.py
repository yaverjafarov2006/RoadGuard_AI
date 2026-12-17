import json
from pathlib import Path
import unittest

from tools.summarize import summary
import roadguard_rtx as rtx

ROOT = Path(__file__).resolve().parents[1]


class Release(unittest.TestCase):
    def test_verified_source_bytes(self):
        for name, digest in rtx.VERIFIED.items():
            if name.startswith("app/") or name == "requirements.txt":
                self.assertEqual(rtx.sha(ROOT / "windows" / name), digest)

    def test_redacted_timing(self):
        data = json.loads((ROOT/"metrics/iphone.json").read_text())
        rec = summary(data)
        self.assertEqual([rec[k] for k in ("samples","p95_ms","median_ms","model_median_ms")],
                         [224, 190, 121, 45.2])
        self.assertTrue(set(data) <= {"model", "title", "sha256", "thresholds", "processed_fps",
                         "samples", "median_ms", "p95_ms", "session_model_ms", "session_display_ms", "note"})
        data["samples"] -= 1
        with self.assertRaises(ValueError):
            summary(data)

    def test_validation(self):
        d = json.loads((ROOT/"metrics/validation.json").read_text())
        self.assertEqual(d["negative_frames"] + d["positive_frames"], d["images"])
        for r, f in zip(d["d40_operating_points"], [.217, .195, .385], strict=True):
            self.assertEqual(r["tp"] + r["fn"], 29)
            self.assertEqual(round(2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]), 3), f)

    def test_gpu_provider_verification(self):
        event = {"cat":"Node", "args":{"op_name":"Conv","provider":"CUDAExecutionProvider"}}
        self.assertEqual(rtx.check_profile([event]), 1)
        event["args"]["provider"] = "CPUExecutionProvider"
        with self.assertRaises(RuntimeError):
            rtx.check_profile([event])

    def test_box_overlap(self):
        box = [0, 0, 2, 2]
        self.assertEqual(rtx.iou(box, box), 1)
        self.assertEqual(rtx.iou(box, [2, 0, 3, 1]), 0)
        self.assertAlmostEqual(rtx.iou(box, [1, 0, 3, 2]), 1/3)
