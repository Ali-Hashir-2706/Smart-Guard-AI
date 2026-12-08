import { useCallback, useEffect, useState } from "react";
import { api } from "./api";

/* Poll an API path. The next request starts only after the previous one ends. */
export function usePoll(path, ms = 2000) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    let timer;
    const run = async () => {
      try {
        const next = await api(path);
        if (live) { setData(next); setError(""); }
      } catch (e) {
        if (live) setError(e.message);
      }
      if (live) timer = setTimeout(run, ms);
    };
    run();
    return () => { live = false; clearTimeout(timer); };
  }, [path, ms, tick]);
  return { data, error, refresh: useCallback(() => setTick((t) => t + 1), []) };
}
