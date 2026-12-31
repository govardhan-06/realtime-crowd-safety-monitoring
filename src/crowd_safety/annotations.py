from typing import Any

import cv2
import numpy as np

from .config import ROIConfig
from .types import CrowdFeatureRecord, FusionPoint, Incident, TrackObservation, ViolenceEvidence


def _put_contrasted_text(image: Any, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    scale = max(0.45, min(image.shape[1] / 640.0, image.shape[0] / 360.0))
    thickness = max(1, round(scale * 2))
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, color, thickness, cv2.LINE_AA)


def annotate_frame(
    image: Any,
    frame_index: int,
    timestamp_s: float,
    *,
    tracks: tuple[TrackObservation, ...] = (),
    histories: tuple[tuple[TrackObservation, ...], ...] = (),
    rois: tuple[ROIConfig, ...] = (),
    features: tuple[CrowdFeatureRecord, ...] = (),
    violence: ViolenceEvidence | None = None,
    fusion: tuple[FusionPoint, ...] = (),
    incidents: tuple[Incident, ...] = (),
) -> Any:
    annotated = image.copy()
    scale = max(0.45, min(annotated.shape[1] / 640.0, annotated.shape[0] / 360.0))
    line_height = max(18, round(26 * scale))
    has_violence_score = violence is not None and violence.status == "available" and violence.score is not None
    overlay_lines = 1 + len(features) + (1 if has_violence_score else 0) + (2 * len(fusion))
    overlay_bottom = min(annotated.shape[0] - 4, 8 + overlay_lines * line_height)
    overlay = annotated.copy()
    cv2.rectangle(overlay, (4, 4), (annotated.shape[1] - 4, overlay_bottom), (18, 28, 26), -1)
    cv2.addWeighted(overlay, 0.68, annotated, 0.32, 0, annotated)
    _put_contrasted_text(annotated, f"frame={frame_index} time={timestamp_s:.3f}s", (8, 20), (0, 220, 220))
    for roi in rois:
        points = [(int(x), int(y)) for x, y in roi.polygon]
        thickness = max(2, round(scale * 2))
        cv2.polylines(annotated, [np.array(points)], True, (255, 180, 0), thickness)
        _put_contrasted_text(annotated, roi.name, points[0], (255, 220, 80))
    for track in tracks:
        x1, y1, x2, y2 = map(int, track.box_xyxy)
        thickness = max(2, round(scale * 2))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 240, 80), thickness)
        _put_contrasted_text(annotated, f"id={track.track_id}", (x1, max(16, y1 - 5)), (80, 255, 120))
    for history in histories:
        points = [(int(x), int(y)) for x, y in (observation.center_xy for observation in history)]
        if len(points) > 1:
            cv2.polylines(annotated, [np.array(points)], False, (0, 180, 255), 1)
    overlay_y = 38
    for feature in features:
        count = feature.occupancy if feature.occupancy is not None else "-"
        density = "-" if feature.density_delta is None else f"{feature.density_delta:+.2f}"
        speed = "-" if feature.mean_speed_px_s is None else f"{feature.mean_speed_px_s:.1f}"
        _put_contrasted_text(annotated, f"crowd {feature.roi_name}: people={count} densityΔ={density} speed={speed}", (8, overlay_y), (0, 120, 120))
        overlay_y += line_height
    if has_violence_score:
        _put_contrasted_text(annotated, f"violence score={violence.score:.2f}", (8, overlay_y), (0, 0, 150))
        overlay_y += line_height
    for point in fusion:
        incident = next((item for item in incidents if item.region_id == point.region_id), None)
        risk_text = (
            f"risk: {point.fused_risk:.2f} {incident.severity} / {incident.state}"
            if incident else f"risk: {point.fused_risk:.2f} / no incident"
        )
        _put_contrasted_text(annotated, risk_text, (8, overlay_y), (0, 0, 150))
        overlay_y += line_height
        reasons = " | ".join(point.reason_codes[:3]) or "none"
        _put_contrasted_text(annotated, f"reasons: {reasons}", (8, overlay_y), (0, 0, 150))
        overlay_y += line_height
    return annotated
