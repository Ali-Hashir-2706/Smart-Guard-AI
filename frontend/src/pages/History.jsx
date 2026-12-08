import { useState } from "react";
import { api, when } from "../api";
import { usePoll } from "../hooks";

const SIZE = 25;
const STATUSES = ["new", "acknowledged", "confirmed", "false_alarm"];

export default function History() {
  const [filters, setFilters] = useState({ category: "", status: "", from: "", to: "" });
  const [page, setPage] = useState(0);
  const [error, setError] = useState("");
  const query = new URLSearchParams();
  if (filters.category) query.set("category", filters.category);
  if (filters.status) query.set("status", filters.status);
  if (filters.from) query.set("since", new Date(`${filters.from}T00:00`).getTime() / 1000);
  if (filters.to) query.set("until", new Date(`${filters.to}T00:00`).getTime() / 1000 + 86400);
  const list = usePoll(`/events?${query}&limit=${SIZE}&offset=${page * SIZE}`, 5000);
  const total = list.data?.total ?? 0;
  const set = (key) => (e) => { setFilters({ ...filters, [key]: e.target.value }); setPage(0); };
  const review = async (id, status) => {
    try {
      await api(`/events/${id}`, { method: "PATCH", body: { status } });
      setError("");
    } catch (e) {
      setError(e.message);
    }
    list.refresh();
  };

  return (
    <section>
      <h2>Detection history</h2>
      <div className="row filters">
        <label>Category<select value={filters.category} onChange={set("category")}><option value="">All</option><option>fire</option><option>smoke</option></select></label>
        <label>Status<select value={filters.status} onChange={set("status")}><option value="">All</option>{STATUSES.map((s) => <option key={s} value={s}>{s.replace("_", " ")}</option>)}</select></label>
        <label>From<input type="date" value={filters.from} onChange={set("from")} /></label>
        <label>To<input type="date" value={filters.to} onChange={set("to")} /></label>
        <a className="button" href={`/api/events/export.csv?${query}`}>Download CSV report</a>
      </div>
      {(error || list.error) && <p className="error">{error || list.error}</p>}
      <div className="table panel">
        <table>
          <thead><tr><th>Time</th><th>Camera</th><th>Category</th><th>Confidence</th><th>Delay</th><th>Snapshot</th><th>Status</th></tr></thead>
          <tbody>
            {list.data?.events.map((e) => (
              <tr key={e.id}>
                <td>{when(e.detected_at)}</td>
                <td>{e.camera_name}</td>
                <td><span className={`tag ${e.category}`}>{e.category}</span></td>
                <td>{Math.round(e.confidence * 100)}%</td>
                <td>{e.latency_s.toFixed(1)} s</td>
                <td>{e.snapshot ? <a href={`/api/events/${e.id}/snapshot`} target="_blank" rel="noreferrer">View</a> : "-"}</td>
                <td><select value={e.status} onChange={(ev) => review(e.id, ev.target.value)} aria-label="Review status">{STATUSES.map((s) => <option key={s} value={s}>{s.replace("_", " ")}</option>)}</select></td>
              </tr>
            ))}
          </tbody>
        </table>
        {total === 0 && <p className="muted">No events match these filters.</p>}
      </div>
      <div className="row">
        <button disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
        <span>{total} events, page {page + 1} of {Math.max(1, Math.ceil(total / SIZE))}</span>
        <button disabled={(page + 1) * SIZE >= total} onClick={() => setPage(page + 1)}>Next</button>
      </div>
    </section>
  );
}
