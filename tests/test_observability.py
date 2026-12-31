import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from crowd_safety.annotations import annotate_frame
from crowd_safety.config import load_config
from crowd_safety.runner import process_video
from crowd_safety.streaming import EventBuffer
from crowd_safety.types import (
    CrowdFeatureRecord,
    DetectionResult,
    FusionPoint,
    Incident,
    PersonDetection,
    StageHealth,
    TrackObservation,
    TrackingResult,
    ViolenceEvidence,
)
from tests.support.synthetic_video import create_video


class _Detector:
    def detect(self, packet):
        return DetectionResult(
            (PersonDetection(packet.source_id, packet.frame_index, packet.timestamp_s, (8, 8, 18, 20), 0.9),),
            StageHealth("detector", "available", model="fake"),
        )


class _Tracker:
    def update(self, packet, detections=()):
        x = 10.0 + packet.frame_index
        return TrackingResult(
            (TrackObservation(packet.source_id, 1, packet.frame_index, packet.timestamp_s, (x, 14), (x - 5, 8, x + 5, 20), 0.9),),
            StageHealth("tracker", "available", model="fake"),
        )


class _Violence:
    health = StageHealth("violence", "available", model="fake")

    def infer(self, window):
        return ViolenceEvidence(
            window.packets[0].source_id, None, window.start_s, window.end_s, 0.8,
            "fake", "test", (("safe", 0), ("unsafe", 1)), "available",
        )


def _config(root: Path, source: Path, *, perception_enabled: bool = True) -> Path:
    path = root / "pipeline.toml"
    path.write_text(f'''\
[input]
path = "{source}"
[output]
directory = "{root / 'artifacts'}"
[processing]
target_fps = 6.0
resize = [32, 24]
[perception]
enabled = {str(perception_enabled).lower()}
cadence_fps = 6.0
[crowd]
window_s = 0.2
min_track_history = 2
[[crowd.rois]]
name = "zone"
polygon = [[0, 0], [32, 0], [32, 24], [0, 24]]
[violence]
enabled = true
backend = "huggingface"
clip_duration_s = 0.2
sample_count = 3
cadence_s = 0.1
[fusion]
candidate_threshold = 0.1
active_threshold = 0.2
persistence_s = 0.1
''')
    return path


class ObservabilityTest(unittest.TestCase):
    def test_run_emits_capabilities_signals_and_feature_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            create_video(source, frame_count=6)
            events = []
            result = process_video(
                load_config(_config(root, source)), detector=_Detector(), tracker=_Tracker(),
                violence_classifier=_Violence(), event_sink=events.append,
            )
            metadata = json.loads(result.metadata_path.read_text())
            metrics = json.loads(result.metrics_path.read_text())

        capabilities = next(event for event in events if event["type"] == "capabilities")
        signal = next(event for event in events if event["type"] == "signals")
        complete = events[-1]
        self.assertTrue(capabilities["components"]["motion_entropy"]["enabled"])
        self.assertFalse(capabilities["components"]["flow"]["enabled"])
        self.assertEqual(capabilities["components"]["flow"]["detail"], "no LOI configured")
        self.assertIn("occupancy", signal["crowd"])
        self.assertIn("smoothed_score", signal["violence"])
        self.assertIn("fused_risk", signal["fusion"])
        self.assertIn("incident", signal)
        self.assertEqual(metadata["capabilities"], capabilities["components"])
        self.assertGreater(metrics["feature_coverage"]["occupancy"]["total"], 0)
        self.assertLess(metrics["feature_coverage"]["occupancy"]["percentage"], 100)
        self.assertEqual(complete["feature_coverage"], metrics["feature_coverage"])

    def test_disabled_perception_signal_keeps_entropy_status_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            create_video(source, frame_count=6)
            events = []
            process_video(
                load_config(_config(root, source, perception_enabled=False)),
                violence_classifier=_Violence(), event_sink=events.append,
            )

        signal = next(event for event in events if event["type"] == "signals")
        self.assertEqual(signal["crowd"]["status"], "unavailable")
        self.assertEqual(signal["motion_entropy"]["status"], "unavailable")

    def test_event_buffer_keeps_signals_when_frames_are_evicted(self):
        buffer = EventBuffer(limit=3)
        buffer.publish({"type": "frame", "frame_index": 1})
        buffer.publish({"type": "signals", "timestamp_s": 1.0})
        buffer.publish({"type": "frame", "frame_index": 2})
        buffer.publish({"type": "capabilities", "components": {}})

        _, events = buffer.since(0)

        self.assertEqual([event["type"] for event in events], ["signals", "frame", "capabilities"])

    def test_overlay_includes_operational_fusion_and_incident_fields(self):
        feature = CrowdFeatureRecord(
            "camera-1", "zone", 1.0, "available", occupancy=4, density_delta=0.5,
            mean_speed_px_s=12.0, direction_disorder=0.7, motion_entropy=0.6,
            motion_entropy_status="available",
        )
        point = FusionPoint(
            "camera-1", "zone", 1.0, "temporal", feature, "available", 0.8, "available",
            0.0, 1.0, 0.8, False, {}, 0.8, 0.6, 1.0, 0.75,
            ("combined_evidence", "persistent_signal", "crowd_movement"),
        )
        incident = Incident("incident-1", "camera-1", "zone", "escalating", "high", 0.0, 1.0, None, 0.75, point.reason_codes)

        with patch("crowd_safety.annotations.cv2.putText") as put_text, patch("crowd_safety.annotations.cv2.rectangle") as rectangle, patch("crowd_safety.annotations.cv2.addWeighted") as add_weighted:
            annotate_frame(
                np.zeros((24, 32, 3), dtype=np.uint8), 1, 1.0, features=(feature,),
                violence=ViolenceEvidence("camera-1", None, 0.0, 1.0, 0.8, "fake", "test", (("safe", 0),), "available"),
                fusion=(point,), incidents=(incident,),
            )

        texts = [call.args[1] for call in put_text.call_args_list]
        self.assertTrue(any(text.startswith("crowd zone: people=4") for text in texts))
        self.assertFalse(any("available" in text or "insufficient" in text or "degraded" in text for text in texts))
        self.assertTrue(any(call.args[-1] == -1 for call in rectangle.call_args_list))
        self.assertEqual(add_weighted.call_args.args[1], 0.68)
        self.assertEqual(add_weighted.call_args.args[3], 0.32)
        self.assertIn("risk: 0.75 high / escalating", texts)
        self.assertIn("reasons: combined_evidence | persistent_signal | crowd_movement", texts)
        with patch("crowd_safety.annotations.cv2.putText") as put_text:
            annotate_frame(np.zeros((24, 32, 3), dtype=np.uint8), 1, 1.0, fusion=(point,))
        self.assertIn("risk: 0.75 / no incident", [call.args[1] for call in put_text.call_args_list])


if __name__ == "__main__":
    unittest.main()
