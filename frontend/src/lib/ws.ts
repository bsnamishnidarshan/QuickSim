"use client";

import { useEffect, useRef, useState } from "react";
import { getWsBaseUrl } from "./api";

export interface SimulationProgressEvent {
  run_id: string;
  status: "queued" | "running" | "completed" | "failed";
  completed_paths: number;
  total_paths: number;
  progress_pct: number;
  interim_breach_prob?: number | null;
  duration_ms?: number | null;
  error_message?: string | null;
}

interface UseSimulationSocketResult {
  event: SimulationProgressEvent | null;
  connected: boolean;
  error: string | null;
}

export function useSimulationSocket(
  runId: string | null,
  onComplete?: (runId: string) => void
): UseSimulationSocketResult {
  const [event, setEvent] = useState<SimulationProgressEvent | null>(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  useEffect(() => {
    if (!runId) {
      setEvent(null);
      setConnected(false);
      return;
    }

    let isClosed = false;
    let retryCount = 0;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let ws: WebSocket | null = null;

    const connect = () => {
      if (isClosed) return;
      const url = `${getWsBaseUrl()}/ws/simulations/${runId}`;
      ws = new WebSocket(url);

      ws.onopen = () => {
        setConnected(true);
        setError(null);
        retryCount = 0;
      };

      ws.onmessage = (msg) => {
        try {
          const parsed = JSON.parse(msg.data) as SimulationProgressEvent;
          setEvent(parsed);
          if (parsed.status === "completed") {
            isClosed = true;
            onCompleteRef.current?.(runId);
          } else if (parsed.status === "failed") {
            isClosed = true;
            setError(parsed.error_message ?? "Simulation failed");
          }
        } catch {
          setError("Malformed progress payload");
        }
      };

      ws.onerror = () => {
        setError("WebSocket connection error");
      };

      ws.onclose = () => {
        setConnected(false);
        if (!isClosed && retryCount < 4) {
          const delayMs = Math.min(4000, 400 * Math.pow(2, retryCount));
          retryCount += 1;
          retryTimer = setTimeout(connect, delayMs);
        }
      };
    };

    connect();

    return () => {
      isClosed = true;
      if (retryTimer) clearTimeout(retryTimer);
      if (ws && ws.readyState < WebSocket.CLOSING) {
        ws.close();
      }
    };
  }, [runId]);

  return { event, connected, error };
}
