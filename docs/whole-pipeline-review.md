# Whole Pipeline — Project Review View

![AI-Based Real-Time Crowd Safety Monitoring pipeline](whole-pipeline-review.svg)

## Simple explanation

1. A local video is decoded frame by frame. The runner keeps timestamps, resizes frames, and schedules processing at a configured FPS.
2. YOLO26n finds people. ByteTrack links detections into short-lived source-local tracks.
3. Track history and the configured ROI produce interpretable crowd signals: occupancy, density change, speed, acceleration, disorder, convergence, dispersal, counter-flow, and congestion. Farneback optical flow adds motion entropy; line-of-interest flow is optional.
4. A separate rolling clip branch uses the X3D-M violence adapter to produce timestamped violent/non-violent evidence. Model health is explicit: unavailable evidence is not treated as a normal zero score.
5. The fusion layer aligns both branches by time and ROI, normalizes and smooths them, applies configured weights and persistence, and emits reason codes.
6. The incident engine turns repeated evidence into one evolving incident with deduplication, hysteresis, severity, and lifecycle states.
7. The system captures a snapshot and bounded evidence clips, stores JSONL/audit artifacts, and exposes the run through FastAPI/WebSocket and PostgreSQL persistence.
8. The Next.js dashboard shows the annotated frame, signal timeline, reason codes, incident state, and evidence. A human can acknowledge, dismiss, or internally escalate the incident.

## What is deliberately separate

- The VLM explanation is optional and downstream. It summarizes an already-created incident; it never controls incident state, severity, fusion, or escalation. The current development configuration keeps it disabled.
- Colab/Google Drive is the evaluation and training lane for X3D experiments and dataset-backed metrics. It is not required for the local runtime path.
- RTSP/webcam input and autonomous emergency dispatch are outside the current implemented review path.

## Technologies and algorithms in the diagram

| Area | Integrated technology / algorithm |
|---|---|
| Video | Python 3.11, OpenCV, FFmpeg-compatible media, deterministic frame scheduler |
| People | Ultralytics YOLO26n, person-class filtering |
| Tracking | ByteTrack, source-local temporary IDs |
| Crowd signals | ROI track history, kinematic proxies, direction disorder, convergence/dispersal, counter-flow, congestion |
| Motion | Farneback dense optical flow, normalized Shannon motion entropy, optional LOI flow rates |
| Violence | X3D-M checkpoint, PyTorch/PyTorchVideo/Transformers adapter, rolling 3-second / 16-frame clips |
| Fusion | Timestamp alignment, normalization, smoothing, weighted deterministic strategies, persistence, hysteresis, decay |
| Incidents | Candidate/active/escalating/critical/resolving/closed lifecycle, severity, reason codes, deduplication |
| Product layer | FastAPI, Uvicorn, WebSocket run stream, PostgreSQL, psycopg, Next.js |
| Evaluation | Colab, Google Drive manifests, M3A/M3B model comparison, M6 operational metrics and ablations |

The diagram is intentionally a review view rather than a deployment topology: it shows what each stage does and where each technology belongs without implying distributed infrastructure that is not currently needed.
