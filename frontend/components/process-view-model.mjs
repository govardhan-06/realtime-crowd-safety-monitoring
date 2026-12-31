export function processState(events, sourceTime = null) {
  const frame = [...events].reverse().find((event) => event.type === 'frame');
  sourceTime ??= frame?.timestamp_s ?? null;
  const latest = (type) => [...events].reverse().find((event) => event.type === type);
  const complete = latest('complete');
  const signals = events.filter((event) => event.type === 'signals' && (sourceTime == null || event.timestamp_s <= sourceTime));
  return {
    latestSignal: signals.at(-1) ?? null,
    capabilities: latest('capabilities')?.components ?? complete?.capabilities ?? {},
    coverage: complete?.feature_coverage ?? {},
    timeline: signals.slice(-60),
  };
}

export function alertForEvent(event, previousEvents = [], violenceThreshold = 0.7) {
  if (event.type === 'incident' && ['high', 'critical'].includes(event.severity) && ['candidate', 'active', 'escalating', 'critical'].includes(event.state)) {
    const seen = previousEvents.some((item) => item.type === 'incident' && item.incident_id === event.incident_id && item.timestamp_s === event.timestamp_s && item.state === event.state);
    if (seen) return null;
    return { kind: 'safety', key: `safety:${event.incident_id}:${event.timestamp_s}:${event.state}`, title: 'Safety issue detected', detail: `${event.severity} · ${event.state}` };
  }
  if (event.type !== 'signals' || !Number.isFinite(event.violence?.score) || event.violence.score < violenceThreshold) return null;
  const previous = [...previousEvents].reverse().find((item) => item.type === 'signals' && item.roi_name === event.roi_name);
  if (previous && Number.isFinite(previous.violence?.score) && previous.violence.score >= violenceThreshold) return null;
  return { kind: 'violence', key: `violence:${event.roi_name}:${event.timestamp_s}`, title: 'Violence detected', detail: `${event.roi_name} · score ${event.violence.score.toFixed(2)}` };
}

export function seriesPoints(events, valueFor) {
  const width = Math.max(events.length - 1, 1);
  return events.map((event, index) => {
    const value = valueFor(event);
    const draw = Number.isFinite(value);
    return {
      x: (index / width) * 100,
      y: draw ? (1 - value) * 100 : null,
      value: draw ? value : null,
      draw,
    };
  });
}

export function signalHealth(signal) {
  if (!signal) return [];
  return [
    `crowd ${signal.crowd.status || 'unavailable'}`,
    `motion ${signal.motion_entropy.status || 'unavailable'}`,
  ];
}
