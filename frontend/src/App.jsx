import { useEffect, useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import Login from "./pages/Login";
import Monitor from "./pages/Monitor";
import Analyze from "./pages/Analyze";
import History from "./pages/History";
import System from "./pages/System";

const PAGES = { monitor: "Monitor", analyze: "Analyze image", history: "History", system: "System" };
const pageFromHash = () => (PAGES[location.hash.slice(1)] ? location.hash.slice(1) : "monitor");

export default function App() {
  const [user, setUser] = useState(undefined);
  useEffect(() => {
    api("/me").then(setUser).catch(() => setUser(null));
    const out = () => setUser(null);
    window.addEventListener("signed-out", out);
    return () => window.removeEventListener("signed-out", out);
  }, []);
  if (user === undefined) return null;
  if (!user) return <Login onDone={() => api("/me").then(setUser)} />;
  return <Shell user={user} onSignOut={() => api("/logout", { method: "POST" }).finally(() => setUser(null))} />;
}

function beep() {
  try {
    const ctx = new AudioContext();
    const osc = ctx.createOscillator();
    osc.frequency.value = 880;
    osc.connect(ctx.destination);
    osc.onended = () => ctx.close();
    osc.start();
    osc.stop(ctx.currentTime + 0.5);
  } catch { /* sound is optional */ }
}

function Shell({ user, onSignOut }) {
  const [page, setPage] = useState(pageFromHash);
  const [sound, setSound] = useState(false);
  const alerts = usePoll("/events?status=new&limit=20", 2000);
  const newest = alerts.data?.events[0]?.id ?? 0;
  const total = alerts.data?.total ?? 0;

  useEffect(() => {
    const change = () => setPage(pageFromHash());
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  useEffect(() => {
    if (sound && newest) beep();
  }, [newest, sound]);
  useEffect(() => {
    document.title = total ? `(${total}) ALERT - SmartGuard AI` : "SmartGuard AI";
  }, [total]);

  return (
    <>
      <header>
        <strong className="brand">SmartGuard AI</strong>
        <nav>
          {Object.entries(PAGES).map(([key, label]) => (
            <a key={key} href={`#${key}`} className={page === key ? "active" : ""}>{label}</a>
          ))}
        </nav>
        <label className="check"><input type="checkbox" checked={sound} onChange={(e) => { setSound(e.target.checked); if (e.target.checked) beep(); }} /> Alarm sound</label>
        <button onClick={onSignOut}>Sign out</button>
      </header>
      {alerts.error && <div className="banner bad">Connection lost: {alerts.error}. Alerts are not updating.</div>}
      {total > 0 && (
        <div className="banner alarm" role="alert">
          {total} unreviewed {total === 1 ? "alert" : "alerts"}. Latest: {alerts.data.events[0].category} on {alerts.data.events[0].camera_name}.
          <a href="#monitor">Review</a>
        </div>
      )}
      {user.demo_mode && <div className="banner demo">Demo mode: no trained model is loaded. Detections come from a colour and motion heuristic and are not reliable.</div>}
      <main>
        {page === "monitor" && <Monitor alerts={alerts} />}
        {page === "analyze" && <Analyze />}
        {page === "history" && <History />}
        {page === "system" && <System />}
      </main>
      <footer>Experimental supplementary warning system. It does not replace certified fire alarms, smoke detectors or safety procedures.</footer>
    </>
  );
}
