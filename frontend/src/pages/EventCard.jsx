import { when } from "../api";

export default function EventCard({ event, onReview }) {
  return (
    <article className={`event ${event.category}`}>
      {event.snapshot && (
        <a href={`/api/events/${event.id}/snapshot`} target="_blank" rel="noreferrer">
          <img src={`/api/events/${event.id}/snapshot`} alt={`Snapshot of ${event.category}`} loading="lazy" />
        </a>
      )}
      <div>
        <strong>{event.category.toUpperCase()}</strong> {Math.round(event.confidence * 100)}%
        <div>{event.camera_name}</div>
        <div className="muted">{when(event.detected_at)}</div>
        <div className="muted">Verified over {event.frames_hit} frames in {event.latency_s.toFixed(1)} s</div>
        <div className="row">
          {event.status === "new" && <button onClick={() => onReview(event.id, "acknowledged")}>Acknowledge</button>}
          <button disabled={event.status === "confirmed"} onClick={() => onReview(event.id, "confirmed")}>Real hazard</button>
          <button disabled={event.status === "false_alarm"} onClick={() => onReview(event.id, "false_alarm")}>False alarm</button>
        </div>
      </div>
    </article>
  );
}
