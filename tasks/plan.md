# Implementation Plan: Demo Observability and Full-Pipeline Reporting

## Overview

Make the existing offline and near-real-time run path explain its configured capabilities, live evidence, feature availability, and incident evolution without changing detector/tracker models, fusion weights, persistence, or infrastructure.

## Decisions

- `process_video()` remains the source of truth; its existing event sink carries additive `capabilities`, `signals`, and enriched `complete` events.
- Feature coverage is computed from emitted crowd/fusion evidence. Missing, insufficient, degraded, and unavailable values remain explicit and never become zero/normal evidence.
- Flow is reported as disabled when no LOI is configured. No generic LOI is invented.
- The dashboard uses the existing React, CSS, and visual vocabulary. A small pure view-model module supports Node tests; SVG paths use native browser markup and no chart library.

## Ordered tasks

1. Add capability reporting, feature coverage, and live signal telemetry to the runner; cover enabled, disabled, and unavailable cases with focused tests.
2. Expand the annotated-video overlay with compact operational evidence while retaining tracks and ROI rendering; cover available and missing values.
3. Render telemetry in `/process` with signal cards, capability/coverage reports, and a recent SVG timeline; add pure frontend tests and responsive CSS.
4. Document representative-video validation, run focused/full automated checks, perform available local/browser validation, independently review, and record the result.

## Acceptance criteria

- Every run emits one capability event, signals for every fusion point, and completion coverage; run metadata persists the capability report and metrics persist coverage.
- The overlay and UI show evidence health separately from numerical evidence, and show no invented flow value without an LOI.
- Existing frame, stage, incident, error, and completion WebSocket consumers remain compatible.
- Tests prove the new contracts, error/disabled behavior, and visual data transforms; runtime claims distinguish synthetic/local proof from real model/video proof.
