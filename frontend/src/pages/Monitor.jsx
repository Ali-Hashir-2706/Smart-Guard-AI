import { useEffect, useState } from "react";
import { api } from "../api";
import { usePoll } from "../hooks";
import AddCamera from "./AddCamera";
import CameraCard from "./CameraCard";
import EventCard from "./EventCard";

export default function Monitor({ alerts }) {
  const cameras = usePoll("/cameras", 2000);
  const [error, setError] = useState("");
  const [frame, setFrame] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setFrame((f) => f + 1), 400);
    return () => clearInterval(timer);
  }, []);

  const act = async (fn) => {
    try {
      await fn();
      setError("");
    } catch (e) {
      setError(e.message);
    }
    cameras.refresh();
    alerts.refresh();
  };
  const review = (id, status) => act(() => api(`/events/${id}`, { method: "PATCH", body: { status } }));
  const alarmed = new Set(alerts.data?.events.map((e) => e.camera_id));

  return (
    <div className="monitor">
      <section>
        <h2>Cameras</h2>
        {(error || cameras.error) && <p className="error">{error || cameras.error}</p>}
        {cameras.data?.length === 0 && <p className="muted">No cameras yet. Add a video file, stream or webcam below.</p>}
        <div className="grid">
          {cameras.data?.map((c) => <CameraCard key={c.id} camera={c} frame={frame} alarmed={alarmed.has(c.id)} act={act} />)}
        </div>
        <AddCamera onAdded={cameras.refresh} />
      </section>
      <aside>
        <h2>Alerts</h2>
        {alerts.data?.events.length === 0 && <p className="muted">No unreviewed alerts.</p>}
        {alerts.data?.events.map((e) => <EventCard key={e.id} event={e} onReview={review} />)}
      </aside>
    </div>
  );
}
