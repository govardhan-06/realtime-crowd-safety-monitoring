import test from 'node:test';
import assert from 'node:assert/strict';
import { alertForEvent, processState, seriesPoints, signalHealth } from './process-view-model.mjs';

const signal = (timestamp_s, value, incident = null) => ({
  type: 'signals',
  timestamp_s,
  crowd: { occupancy: 4, status: 'available' },
  motion_entropy: { value: 0.6, status: 'available' },
  violence: { score: value, smoothed_score: value, status: 'available' },
  fusion: { crowd_risk: value / 2, persistence_s: 1, fused_risk: value, reason_codes: ['crowd_movement'] },
  incident,
});

test('process state uses the latest telemetry and completion summary', () => {
  const capabilities = { type: 'capabilities', components: { flow: { enabled: false, detail: 'no LOI configured' } } };
  const complete = { type: 'complete', feature_coverage: { occupancy: { available: 3, total: 4, percentage: 75 } } };
  const state = processState([capabilities, signal(1, 0.4), signal(2, 0.8, { state: 'active', severity: 'high' }), complete]);

  assert.equal(state.latestSignal.timestamp_s, 2);
  assert.equal(state.capabilities.flow.detail, 'no LOI configured');
  assert.equal(state.coverage.occupancy.percentage, 75);
  assert.equal(state.timeline.length, 2);
});

test('process state never displays telemetry ahead of the current frame', () => {
  const state = processState([
    signal(2, 0.4),
    signal(8, 0.9, { state: 'active', severity: 'high' }),
  ], 3);

  assert.equal(state.latestSignal.timestamp_s, 2);
  assert.deepEqual(state.timeline.map((item) => item.timestamp_s), [2]);
});

test('alerts only fire on a violence threshold crossing or incident transition', () => {
  const positive = signal(2, 0.8);
  assert.equal(alertForEvent(signal(2, 0.6), [signal(1, 0.2)]), null);
  assert.equal(alertForEvent(positive, [signal(1, 0.2)]).kind, 'violence');
  assert.equal(alertForEvent(positive, [positive]), null);
  assert.equal(alertForEvent({ type: 'incident', incident_id: 'i-1', state: 'active', severity: 'medium', timestamp_s: 2 }, []), null);
  assert.equal(alertForEvent({ type: 'incident', incident_id: 'i-1', state: 'active', severity: 'high', timestamp_s: 2 }, []).kind, 'safety');
  assert.equal(alertForEvent({ type: 'incident', incident_id: 'i-1', state: 'critical', severity: 'critical', timestamp_s: 3 }, []).kind, 'safety');
});

test('series points ignore unavailable values without inventing a zero', () => {
  const points = seriesPoints([
    signal(1, 0.2),
    { ...signal(2, null), violence: { score: null, smoothed_score: null, status: 'unavailable' } },
    signal(3, 0.8),
  ], (item) => item.violence.smoothed_score);

  assert.deepEqual(points.map((point) => point.value), [0.2, null, 0.8]);
  assert.equal(points[1].draw, false);
});

test('signal health keeps unavailable and stale evidence explicit', () => {
  const unavailable = { ...signal(1, null), crowd: { status: 'unavailable' }, motion_entropy: { value: null, status: 'unavailable' }, violence: { score: null, smoothed_score: null, status: 'degraded', stale: true } };

  assert.deepEqual(signalHealth(unavailable), ['crowd unavailable', 'motion unavailable']);
});
