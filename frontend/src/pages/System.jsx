import { useState } from "react";
import { api } from "../api";
import { usePoll } from "../hooks";

const fmt = (v) => (v === null || v === undefined ? "-" : typeof v === "number" ? Number(v.toFixed(3)) : v);
const COLUMNS = [["model", "Model"], ["dataset", "Test set"], ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["map50", "mAP50"], ["map50_95", "mAP50-95"], ["false_positive_rate", "FPR"], ["latency_ms", "Latency ms"], ["fps", "FPS"], ["size_mb", "Size MB"]];

export default function System() {
  const { data, error } = usePoll("/system", 5000);
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [message, setMessage] = useState("");
  const change = async (e) => {
    e.preventDefault();
    try {
      await api("/password", { method: "POST", body: { current, new: next } });
      window.dispatchEvent(new Event("signed-out"));
    } catch (err) {
      setMessage(err.message);
    }
  };
  if (!data) return <p>{error || "Loading..."}</p>;
  const { detector, settings } = data;
  const facts = [
    ["Detector", detector.name], ["Mode", detector.mode], ["Model size", detector.size_mb ? `${detector.size_mb} MB` : "-"],
    ["Device", detector.device], ["Active cameras", data.active_cameras], ["Uptime", `${Math.floor(data.uptime_s / 60)} min`],
    ["Frames analyzed per second", settings.process_fps], ["Verification rule", `${settings.min_hits} of ${settings.window} frames`],
    ["Alert cooldown", `${settings.cooldown_s} s`], ["Unreviewed alerts", data.events_by_status.new ?? 0],
    ["Confirmed hazards", data.events_by_status.confirmed ?? 0], ["False alarms", data.events_by_status.false_alarm ?? 0],
  ];
  return (
    <section>
      <h2>System status</h2>
      <dl className="facts panel">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <h2>Model performance</h2>
      {data.evaluations.length === 0 ? <p className="muted">No evaluation results yet. Run research/evaluate.py to add them.</p> : (
        <div className="table panel"><table>
          <thead><tr>{COLUMNS.map(([k, v]) => <th key={k}>{v}</th>)}</tr></thead>
          <tbody>{data.evaluations.map((r, i) => <tr key={i}>{COLUMNS.map(([k]) => <td key={k}>{fmt(r[k])}</td>)}</tr>)}</tbody>
        </table></div>
      )}
      <h2>Change password</h2>
      <form className="panel add" onSubmit={change}>
        <label>Current password<input type="password" value={current} onChange={(e) => setCurrent(e.target.value)} required autoComplete="current-password" /></label>
        <label>New password<input type="password" value={next} onChange={(e) => setNext(e.target.value)} required minLength={8} autoComplete="new-password" /></label>
        <button className="primary">Change and sign out</button>
        {message && <p className="error">{message}</p>}
      </form>
    </section>
  );
}
