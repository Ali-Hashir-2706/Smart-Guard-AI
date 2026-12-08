import { useState } from "react";
import { api } from "../api";
import Settings from "./Settings";

export default function CameraCard({ camera, frame, alarmed, act }) {
  const [open, setOpen] = useState(false);
  const { status } = camera;
  const running = ["starting", "online", "calibrating", "reconnecting"].includes(status.state);
  const hasFrame = (running || status.state === "finished") && status.processed_frames > 0;
  const src = `/api/cameras/${camera.id}/frame?t=${running ? frame : "end"}`;
  const post = (action) => act(() => api(`/cameras/${camera.id}/${action}`, { method: "POST" }));

  return (
    <article className={`camera panel ${alarmed ? "alarmed" : ""}`}>
      <div className="row spread">
        <strong>{camera.name}</strong>
        <span className={`state ${status.state}`}>{status.state}</span>
      </div>
      <div className="screen">{hasFrame ? <img src={src} alt={`View from ${camera.name}`} /> : <span>No picture</span>}</div>
      <div className="muted">
        {camera.kind}: {camera.kind === "file" ? "uploaded video" : camera.source}
        {running && status.processed_frames > 0 && <> | {status.fps} FPS | {status.inference_ms} ms</>}
        {status.suppressed_detections > 0 && <> | {status.suppressed_detections} suppressed</>}
      </div>
      {status.error && <p className="error">{status.error}</p>}
      <div className="row">
        {running ? <button onClick={() => post("stop")}>Stop</button> : <button className="primary" onClick={() => post("start")}>Start</button>}
        <button onClick={() => setOpen(!open)}>{open ? "Close settings" : "Settings"}</button>
        <button className="danger" onClick={() => window.confirm(`Remove ${camera.name}? Event history is kept.`) && act(() => api(`/cameras/${camera.id}`, { method: "DELETE" }))}>Remove</button>
      </div>
      {open && <Settings camera={camera} snapshot={hasFrame ? `/api/cameras/${camera.id}/frame` : null} act={act} running={running} />}
    </article>
  );
}
