import { useState } from "react";
import { api } from "../api";

export default function Login({ onDone }) {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const submit = async (e) => {
    e.preventDefault();
    try {
      await api("/login", { method: "POST", body: { username, password } });
      onDone();
    } catch (err) {
      setError(err.message);
    }
  };
  return (
    <form className="login panel" onSubmit={submit}>
      <h1>SmartGuard AI</h1>
      <p className="muted">Fire and smoke monitoring</p>
      <label>Username<input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required /></label>
      <label>Password<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required /></label>
      {error && <p className="error">{error}</p>}
      <button className="primary">Sign in</button>
    </form>
  );
}
