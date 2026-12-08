import { useState } from "react";
import { api } from "../api";

export default function Analyze() {
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const run = async (file) => {
    if (!file) return;
    setBusy(true); setError(""); setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      setResult(await api("/analyze/image", { method: "POST", form }));
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  };
  return (
    <section>
      <h2>Analyze an image</h2>
      <p className="muted">A single image is checked once, without temporal verification, and is not saved.</p>
      <input type="file" accept="image/*" onChange={(e) => run(e.target.files[0])} />
      {busy && <p>Analyzing...</p>}
      {error && <p className="error">{error}</p>}
      {result && (
        <div className="analysis panel">
          <img src={result.image} alt="Analyzed upload with detection boxes" />
          {result.detections.length === 0 ? <p>No fire or smoke detected. This does not prove the scene is safe.</p> : (
            <ul>{result.detections.map((d, i) => <li key={i}><strong>{d.category}</strong> {Math.round(d.confidence * 100)}%</li>)}</ul>
          )}
          <p className="muted">Detector: {result.detector}</p>
        </div>
      )}
    </section>
  );
}
