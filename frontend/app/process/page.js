'use client';

import Link from 'next/link';
import { useEffect, useRef, useState } from 'react';
import { alertForEvent, processState, seriesPoints, signalHealth } from '../../components/process-view-model.mjs';

const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://127.0.0.1:18765';
const stages = ['ingestion', 'detection/tracking', 'crowd signals', 'violence', 'fusion', 'incident'];
const signalMetrics = [
  ['People', (signal) => signal.crowd.occupancy],
  ['Density Δ', (signal) => signal.crowd.density_delta],
  ['Speed', (signal) => signal.crowd.mean_speed_px_s, 'px/s'],
  ['Disorder', (signal) => signal.crowd.direction_disorder],
  ['Motion entropy', (signal) => signal.motion_entropy.value],
  ['X3D score', (signal) => signal.violence.smoothed_score],
  ['Fused risk', (signal) => signal.fusion.fused_risk],
];

function number(value, suffix = '') {
  return Number.isFinite(value) ? `${value.toFixed(2)}${suffix}` : '—';
}

function SignalTimeline({ events }) {
  const series = [
    ['Violence', 'violence', (event) => event.violence.smoothed_score],
    ['Crowd', 'crowd', (event) => event.fusion.crowd_risk],
    ['Risk', 'risk', (event) => event.fusion.fused_risk],
  ];
  if (!events.length) return <p className="muted">Signal history will appear after fusion produces its first point.</p>;
  return <div className="signal-timeline" role="img" aria-label="Recent violence, crowd risk, and fused risk timeline">
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      {series.map(([, className, valueFor]) => {
        const points = seriesPoints(events, valueFor);
        return points.slice(1).map((point, index) => {
          const previous = points[index];
          return point.draw && previous.draw ? <line className={`timeline-line ${className}`} key={`${className}-${index}`} x1={previous.x} y1={previous.y} x2={point.x} y2={point.y} /> : null;
        });
      })}
      {events.map((event, index) => event.incident ? <circle className="timeline-marker" key={`incident-${index}`} cx={(index / Math.max(events.length - 1, 1)) * 100} cy="8" r="2" /> : null)}
    </svg>
    <div className="timeline-legend"><span><i className="violence" />Violence</span><span><i className="crowd" />Crowd</span><span><i className="risk" />Fused risk</span><span><i className="incident" />Incident state</span></div>
  </div>;
}

export default function ProcessPage() {
  const [file, setFile] = useState(null);
  const [runId, setRunId] = useState(null);
  const [events, setEvents] = useState([]);
  const [status, setStatus] = useState('idle');
  const [error, setError] = useState('');
  const [notification, setNotification] = useState(null);
  const canvasRef = useRef(null);
  const eventsRef = useRef([]);
  const notificationTimer = useRef(null);

  useEffect(() => {
    if (!runId) return undefined;
    const socket = new WebSocket(`${apiBase.replace(/^http/, 'ws')}/runs/${runId}/stream`);
    setStatus('connecting');
    socket.onopen = () => setStatus('connected');
    socket.onmessage = ({ data }) => {
      const event = JSON.parse(data);
      const previousEvents = eventsRef.current;
      eventsRef.current = [...previousEvents, event];
      setEvents(eventsRef.current);
      const nextAlert = alertForEvent(event, previousEvents);
      if (nextAlert) {
        setNotification(nextAlert);
        clearTimeout(notificationTimer.current);
        notificationTimer.current = setTimeout(() => setNotification(null), 6000);
      }
      if (event.type === 'status') setStatus(event.state);
      if (event.type === 'complete') setStatus('completed');
      if (event.type === 'error') { setStatus('failed'); setError(event.message); }
      if (event.type === 'frame' && canvasRef.current) {
        const image = new Image();
        image.onload = () => {
          const canvas = canvasRef.current;
          canvas.width = image.width;
          canvas.height = image.height;
          canvas.getContext('2d').drawImage(image, 0, 0);
        };
        image.src = `data:image/jpeg;base64,${event.jpeg_base64}`;
      }
    };
    socket.onerror = () => { setStatus('connection error'); setError('The processing stream could not be reached.'); };
    return () => { socket.close(); clearTimeout(notificationTimer.current); };
  }, [runId]);

  async function start() {
    if (!file) return;
    setError(''); setNotification(null); eventsRef.current = []; setEvents([]); setStatus('uploading');
    try {
      const response = await fetch(`${apiBase}/runs`, { method: 'POST', body: file, headers: { 'content-type': file.type || 'video/mp4', 'x-filename': file.name } });
      if (!response.ok) throw new Error(`Upload failed (${response.status})`);
      setRunId((await response.json()).run_id);
    } catch (reason) { setStatus('failed'); setError(reason.message); }
  }

  const latest = (type) => [...events].reverse().find((event) => event.type === type);
  const frame = latest('frame');
  const sourceTime = Number.isFinite(Number(frame?.timestamp_s)) ? Number(frame.timestamp_s) : null;
  const incidents = events.filter((event) => event.type === 'incident' && (sourceTime == null || event.timestamp_s <= sourceTime));
  const { latestSignal, capabilities, coverage, timeline } = processState(events, sourceTime);
  const stageStatus = (stage) => {
    const names = { ingestion: [], 'detection/tracking': ['detector', 'tracker'], 'crowd signals': ['crowd_features'], violence: ['violence'], fusion: ['fusion'], incident: ['incident'] };
    if (stage === 'ingestion') return status === 'idle' ? 'waiting' : status;
    const event = [...events].reverse().find((item) => item.type === 'stage' && names[stage].includes(item.stage));
    if (stage === 'violence' && event && event.status !== 'available') return '—';
    return event ? `${event.status}${event.detail ? ` — ${event.detail}` : ''}` : 'waiting';
  };

  return <main className="shell">
    {notification && <div className={`alert-toast ${notification.kind}`} role="alert"><span className="alert-toast-dot" aria-hidden="true" /><div><strong>{notification.title}</strong><span>{notification.detail}</span></div></div>}
    <Link className="back" href="/incidents">← Review incidents</Link>
    <header className="masthead"><div><p className="eyebrow">Near-real-time processing</p><h1>Watch the evidence arrive.</h1><p className="lede">Upload an authorised video, then follow the signals that form a reviewable incident. Human review remains required before escalation.</p></div><div className="live-mark"><span aria-hidden="true" /> {status}</div></header>
    <section className="process-grid">
      <div className="panel"><p className="eyebrow">Input</p><h2>Upload video</h2><input aria-label="Video file" type="file" accept="video/*" onChange={(event) => setFile(event.target.files?.[0] || null)} /><button className="button primary process-button" disabled={!file || ['uploading', 'processing', 'connecting'].includes(status)} onClick={start}>Start processing</button>{file && <p className="muted">{file.name} · {(file.size / 1024 / 1024).toFixed(1)} MB</p>}{error && <p role="alert" className="action-message">{error}</p>}</div>
      <div className="panel viewer-panel"><div className="section-heading"><div><p className="eyebrow">Annotated viewer</p><h2>Current frame</h2></div><span className="state">Near-real-time</span></div><div className="canvas-wrap">{frame ? <canvas ref={canvasRef} aria-label="Latest annotated video frame" /> : <p className="muted">Frames will appear here before processing completes.</p>}</div><div className="viewer-stats"><span>Source time <strong>{frame ? `${Number(frame.timestamp_s).toFixed(1)}s` : '—'}</strong></span><span>Frame <strong>{frame?.frame_index ?? '—'}</strong></span><span>Lag <strong>{frame ? `${Number(frame.lag_s).toFixed(2)}s` : '—'}</strong></span><span>Connection <strong>{status}</strong></span></div>{runId && status === 'completed' && <a className="button secondary" href={`${apiBase}/runs/${runId}/artifact`}>Download annotated.mp4</a>}</div>
    </section>
    <section className="signal-grid">
      <div className="panel"><p className="eyebrow">Current signals</p><h2>{latestSignal ? `${latestSignal.roi_name} at ${Number(latestSignal.timestamp_s).toFixed(1)}s` : 'Awaiting fusion'}</h2>{latestSignal ? <><div className="metric-grid">{signalMetrics.map(([label, valueFor, suffix]) => <div className="metric" key={label}><span>{label}</span><strong>{number(valueFor(latestSignal), suffix)}</strong></div>)}</div><p className="signal-state">{signalHealth(latestSignal).join(' · ')}<br />{latestSignal.incident ? `${latestSignal.incident.severity} · ${latestSignal.incident.state}` : 'No active incident'} · {latestSignal.fusion.reason_codes.join(' · ') || 'No reason codes'}</p></> : <p className="muted">The panel stays blank until crowd and violence evidence can be timestamp-aligned.</p>}</div>
      <div className="panel"><p className="eyebrow">Pipeline capabilities</p><h2>Configured run</h2>{Object.keys(capabilities).length ? <div className="capability-list">{Object.entries(capabilities).filter(([name]) => name !== 'flow').map(([name, component]) => <div className="capability-row" key={name}><strong>{name.replaceAll('_', ' ')}</strong><span data-enabled={component.enabled}>{component.enabled ? 'Enabled' : component.detail || 'Disabled'}</span></div>)}</div> : <p className="muted">Capability reporting begins when the run starts.</p>}</div>
    </section>
    <section className="panel process-panel"><p className="eyebrow">Signal history</p><h2>Risk timeline</h2><SignalTimeline events={timeline} />{Object.keys(coverage).length > 0 && <><h2 className="timeline-title">Feature coverage</h2><div className="coverage-grid">{Object.entries(coverage).map(([name, summary]) => <div key={name}><span>{name.replaceAll('_', ' ')}</span><strong>{summary.percentage == null ? '—' : `${summary.percentage}%`}</strong><small>{summary.available}/{summary.total} available</small></div>)}</div></>}</section>
    <section className="panel process-panel"><p className="eyebrow">Alerting path</p><h2>Stage health</h2><div className="stage-list">{stages.map((stage) => <div className="stage-row" key={stage}><strong>{stage}</strong><span>{stageStatus(stage)}</span></div>)}</div><h2 className="timeline-title">Incident timeline</h2>{incidents.length ? <ol className="timeline">{incidents.map((event, index) => <li key={`${event.incident_id}-${event.timestamp_s}-${index}`}><div className="timeline-dot" /><div><strong>{event.state} · {event.severity}</strong><p>{Number(event.timestamp_s).toFixed(1)}s · risk {Number(event.risk).toFixed(2)} · {event.reason_codes.join(' · ') || 'No reason codes'}</p></div></li>)}</ol> : <p className="muted">No lifecycle transitions have been emitted. Human review remains required before escalation.</p>}</section>
  </main>;
}
