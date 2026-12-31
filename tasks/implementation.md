# Implementation Walkthrough

## 1. Two-Minute Summary

The offline runner and near-real-time `/process` view now expose the evidence that leads to an incident: configured capabilities, timestamp-aligned crowd/violence/fusion signals, feature coverage, and a compact annotated overlay. This improves demo reviewability without changing YOLO26n, ByteTrack, X3D configuration, fusion weights, persistence, storage, or dependencies.

Flow remains explicitly disabled in the shipped development configuration because it has no camera-specific line-of-interest geometry. A human still reviews every incident before escalation.

## 2. Before vs After

Before, the runner emitted frames, stage health, and lifecycle transitions, while the annotation showed tracks, basic crowd data, and violence state. The dashboard could not show the live fused inputs or which configured subsystem was unavailable.

After, each run emits a single `capabilities` event at startup, one `signals` event for every `FusionPoint`, and an additive `complete` summary with coverage. `metadata.json` persists capabilities and `metrics.json` persists availability coverage. The UI derives a current-signal card, recent SVG history, configuration report, and completion coverage from those events.

## 3. Runtime / Data Flow

```mermaid
flowchart LR
  V[Scheduled video frame] --> P[Crowd and violence stages]
  P --> F[FusionPoint]
  F --> S[signals WebSocket event]
  F --> I[IncidentEngine]
  F --> A[Annotated overlay]
  S --> U[/process state and timeline]
  I --> U
  C[capabilities at run start] --> U
  M[metrics feature coverage] --> D[complete event] --> U
```

`process_video()` creates the capability map before adapter creation. It observes each exported crowd field only when the relevant crowd stage is `available`, entropy only when its own feature status is `available`, and violence only when the violence stage is `available`; `None`, insufficient, degraded, and unavailable evidence never increase the available numerator. Fusion output coverage reflects emitted fusion points. The existing event buffer keeps signals as control events when it evicts stale frames.

## 4. Code Map

| File | Important area | Responsibility |
| --- | --- | --- |
| `src/crowd_safety/runner.py` | `_capabilities`, coverage helpers, `process_video` | Emits additive telemetry and persists reports. |
| `src/crowd_safety/annotations.py` | `annotate_frame` | Renders compact operational evidence while preserving tracks and ROI visuals. |
| `frontend/components/process-view-model.mjs` | `processState`, `seriesPoints`, `signalHealth` | Keeps event-to-view transformations pure and testable. |
| `frontend/app/process/page.js` | `SignalTimeline`, `ProcessPage` | Displays current evidence, stage health, capability and coverage reports. |
| `README.md` | representative-video validation | Records the authorised-video validation procedure and limits. |

## 5. Important Design Decisions

- The event contract is additive. Existing `frame`, `stage`, `incident`, `error`, and `complete` consumers remain valid.
- Native SVG and CSS provide the small recent-history chart; no dependency was added.
- Status accompanies nullable evidence: the UI labels crowd, motion, and X3D health (including stale violence) rather than treating an em dash as safe.
- The overlay only shows an incident severity when an incident exists. It displays `no incident` rather than inventing a low severity.
- Flow is a capability report, not a generic visual feature. It becomes enabled only after LOIs are configured for a camera.

## 6. Data and State Changes

There is no schema migration or database change. `metadata.json` gains `capabilities`; `metrics.json` gains `feature_coverage`; `complete` gains both fields. A `signals` event contains raw crowd fields/status, motion entropy/status, raw and smoothed violence/status/staleness, fusion values/reason codes, and the current incident when one exists.

## 7. Failure and Recovery Paths

Disabled perception creates unavailable crowd and motion status in the signal payload. Insufficient, degraded, and unavailable values stay null or status-marked in the overlay, dashboard, and coverage report. The existing run error/frame/stage behavior remains unchanged. This work adds no retries or external calls.

## 8. Frontend Behavior

`/process` retains upload, streaming frames, stage health, and lifecycle timeline. The new panels show empty states before the first fusion point, current evidence once it arrives, configured capabilities at run start, and coverage after completion. The native SVG timeline skips unavailable values instead of plotting a zero. The layout collapses its signal panels and coverage grid for narrow screens.

No browser run was performed: the user requested minimal testing, and authorised demo footage with a usable model runtime was not available locally.

## 9. Production Considerations

The development configuration remains the canonical full pipeline: perception, motion entropy, violence, and fusion are enabled; LOI flow is absent and reported disabled. There are no model, checkpoint, dependency, DB, or fusion-weight changes. Rollback is a normal code rollback because persisted event additions are backward-compatible.

## 10. Verification Evidence

- `PYTHONPYCACHEPREFIX=/private/tmp/crowd-safety-pycache venv/bin/python -m unittest tests.test_observability` — 4 focused telemetry, coverage, overlay, and event-retention tests passed after review fixes.
- `npm test -- --test-name-pattern='process state|series points|signal health'` — frontend view-model tests passed (the command also ran two existing component tests).
- `npm run build` — production frontend build passed. It retained one pre-existing `<img>` optimisation warning in `app/incidents/[id]/page.js`.
- Earlier focused compatibility evidence: `tests.test_observability tests.test_runner tests.test_api` passed (21 tests); the full Python suite passed (122 tests) before the final focused review fix.
- Independent code review and re-review found four evidence-health issues, all fixed; no remaining required findings.

## 11. Risks and Assumptions

- Real detector/tracker/model behavior, browser rendering, and responsive interaction are not proven by the local synthetic checks.
- Representative-video validation must use authorised footage and record detector/tracker calls, track observations, coverage, and stage failures before a demo claim.
- Flow-derived evidence and weighting remain intentionally deferred until camera-specific LOIs exist.

## 12. Must-Read Code Before Production

1. `src/crowd_safety/runner.py` — validate the capability and coverage semantics against the intended operator policy.
2. `src/crowd_safety/annotations.py` — confirm the density and motion labels are acceptable for the actual display resolution.
3. `frontend/app/process/page.js` — inspect how live event health is presented to operators.
4. `configs/pipeline/dev.toml` — review ROI geometry and confirm LOIs remain deliberately absent.

## 13. Questions You Should Be Able to Answer

1. Why does a numerical field from an insufficient/degraded stage not improve availability coverage?
2. What makes a `signals` event different from a frame event in the event buffer?
3. Which payload tells the dashboard that flow is intentionally disabled rather than normal?
4. When is incident severity rendered in the overlay, and why?
5. What real-video evidence is still required before using this in a demo?
