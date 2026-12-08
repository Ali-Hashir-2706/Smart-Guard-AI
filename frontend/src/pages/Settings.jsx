import { useMemo, useState } from "react";
import { api } from "../api";

/* Per-camera thresholds, ignore zones and false-alarm calibration. */
export default function Settings({ camera, snapshot, act, running }) {
  const saved = camera.adaptive;
  const [fire, setFire] = useState(saved.fire_threshold ?? 0.35);
  const [smoke, setSmoke] = useState(saved.smoke_threshold ?? 0.35);
  const [zones, setZones] = useState(saved.ignore_zones ?? []);
  const [drag, setDrag] = useState(null);
  const [seconds, setSeconds] = useState(60);
  const still = useMemo(() => snapshot && `${snapshot}?t=${Date.now()}`, [Boolean(snapshot)]);
  const learned = saved.learned_regions?.length ?? 0;

  const point = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const clamp = (v) => Math.min(1, Math.max(0, v));
    return [clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)];
  };
  const rect = ([a, b]) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
  const finish = () => {
    if (!drag) return;
    const z = rect(drag);
    if (z[2] - z[0] > 0.02 && z[3] - z[1] > 0.02) setZones([...zones, z]);
    setDrag(null);
  };
  const save = (clear_learned = false) => act(() => api(`/cameras/${camera.id}/adaptive`, {
    method: "PUT", body: { fire_threshold: fire, smoke_threshold: smoke, ignore_zones: zones, clear_learned },
  }));

  return (
    <div className="settings">
      {[["Fire threshold", fire, setFire], ["Smoke threshold", smoke, setSmoke]].map(([label, value, set]) => (
        <label key={label}>{label}: {value.toFixed(2)}
          <input type="range" min="0.05" max="0.95" step="0.05" value={value} onChange={(e) => set(Number(e.target.value))} />
        </label>
      ))}
      <p>Ignore zones: drag on the picture. Detections centred inside a zone are never reported.</p>
      {still ? (
        <div className="zones"
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); const p = point(e); setDrag([p, p]); }}
          onPointerMove={(e) => drag && setDrag([drag[0], point(e)])}
          onPointerUp={finish}>
          <img src={still} alt="Still frame for drawing zones" draggable="false" />
          {[...zones, ...(drag ? [rect(drag)] : [])].map((z, i) => (
            <div key={i} style={{ left: `${z[0] * 100}%`, top: `${z[1] * 100}%`, width: `${(z[2] - z[0]) * 100}%`, height: `${(z[3] - z[1]) * 100}%` }} />
          ))}
        </div>
      ) : <p className="muted">Start the camera to draw zones.</p>}
      <div className="row">
        <button className="primary" onClick={() => save()}>Save settings</button>
        {zones.length > 0 && <button onClick={() => setZones([])}>Clear zones (then save)</button>}
      </div>
      <p><strong>Calibration</strong> ({learned} learned regions). Run only while the scene is known to be safe. No alerts are raised on this camera during calibration.</p>
      <div className="row">
        <input type="number" min="5" max="600" value={seconds} onChange={(e) => setSeconds(Number(e.target.value))} aria-label="Calibration seconds" />
        <button disabled={!running} onClick={() => window.confirm(`No alerts for ${seconds} seconds on this camera. Is the scene safe?`) && act(() => api(`/cameras/${camera.id}/calibrate`, { method: "POST", body: { seconds } }))}>Calibrate</button>
        {learned > 0 && <button onClick={() => save(true)}>Forget learned regions</button>}
      </div>
    </div>
  );
}
