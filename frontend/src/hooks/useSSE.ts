import { useEffect } from "react";
import type { SSEEvent } from "../types";

export function useSSE(runId: string | null, onEvent: (e: SSEEvent) => void) {
  useEffect(() => {
    if (!runId) return;
    const es = new EventSource(`/api/stream/${runId}`);

    es.onmessage = (e) => {
      if (e.data === "keepalive") return;
      try {
        const event = JSON.parse(e.data) as SSEEvent;
        onEvent(event);
      } catch {
        // ignore malformed events
      }
    };

    es.onerror = () => {
      // Browser will auto-reconnect; nothing needed here
    };

    return () => es.close();
  }, [runId]); // eslint-disable-line react-hooks/exhaustive-deps
}
