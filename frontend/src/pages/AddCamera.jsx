import { useState } from "react";
import { api } from "../api";

const KINDS = { file: "Video file", stream: "CCTV stream (RTSP/HTTP)", webcam: "Webcam on the server" };

export default function AddCamera({ onAdded }) {
  const [name, setName] = useState("");
  const [kind, setKind] = useState("file");
  const [source, setSource] = useState("");
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const submit = async (e) => {
    e.preventDefault();
    const formElement = e.target;
    setBusy(true);
    setError("");
    try {
      let src = source;
      if (kind === "file") {
        const form = new FormData();
        form.append("file", file);
        src = (await api("/uploads", { method: "POST", form })).source;
      }
      const camera = await api("/cameras", { method: "POST", body: { name, kind, source: src } });
      await api(`/cameras/${camera.id}/start`, { method: "POST" });
      setName(""); setSource(""); setFile(null);
      formElement.reset();
    } catch (err) {
      setError(err.message);
    }
    setBusy(false);
    onAdded();
  };

  return (
    <form className="panel add" onSubmit={submit}>
      <h3>Add camera</h3>
      <label>Name<input value={name} onChange={(e) => setName(e.target.value)} maxLength={80} required placeholder="Warehouse gate" /></label>
      <label>Source type
        <select value={kind} onChange={(e) => { setKind(e.target.value); setSource(""); setFile(null); }}>
          {Object.entries(KINDS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </label>
      {kind === "file" && <label>Video<input key="file" type="file" accept=".mp4,.avi,.mov,.mkv,.webm" onChange={(e) => setFile(e.target.files[0])} required /></label>}
      {kind === "stream" && <label>Stream URL<input key="url" value={source} onChange={(e) => setSource(e.target.value)} required placeholder="rtsp://user:pass@192.168.1.10:554/stream1" /></label>}
      {kind === "webcam" && <label>Device number<input key="device" value={source} onChange={(e) => setSource(e.target.value)} required placeholder="0" /></label>}
      <button className="primary" disabled={busy}>{busy ? "Adding..." : "Add and start"}</button>
      {error && <p className="error">{error}</p>}
    </form>
  );
}
