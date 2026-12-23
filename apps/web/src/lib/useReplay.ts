"use client";
import { useEffect, useState } from "react";
import { create } from "zustand";
import { api, Snapshot } from "./api";

const useStore = create<{
  snapshot: Snapshot | null;
  set: (s: Snapshot | null) => void;
  price: (id: string, p: string) => void;
}>((set) => ({
  snapshot: null,
  set: (snapshot) => set({ snapshot }),
  price: (id, p) =>
    set((s) => ({
      snapshot: s.snapshot && {
        ...s.snapshot,
        prices: { ...s.snapshot.prices, [id]: p },
      },
    })),
}));
export function useReplay(run: string) {
  const snapshot = useStore((s) => s.snapshot);
  const [error, setError] = useState("");
  useEffect(() => {
    let alive = true,
      cursor = 0,
      ws: WebSocket | undefined;
    let refreshTimer: ReturnType<typeof setTimeout> | undefined,
      retry: ReturnType<typeof setTimeout>;
    let loading = false,
      dirty = false;
    useStore.getState().set(null);
    setError("");
    if (!run) return;
    async function refresh() {
      if (loading) {
        dirty = true;
        return;
      }
      loading = true;
      try {
        const s = await api<Snapshot>(`runs/${run}/snapshot`);
        if (alive) {
          useStore.getState().set(s);
          cursor = Math.max(cursor, s.stream_cursor);
          setError("");
        }
      } catch (e) {
        if (alive) setError(String(e));
        throw e;
      } finally {
        loading = false;
        if (alive && dirty) {
          dirty = false;
          schedule();
        }
      }
    }
    function schedule() {
      if (refreshTimer) return;
      refreshTimer = setTimeout(() => {
        refreshTimer = undefined;
        void refresh().catch(() => {
          if (alive) schedule();
        });
      }, 100);
    }
    async function connect(resync: boolean) {
      try {
        if (resync) await refresh();
        if (!alive) return;
        ws = new WebSocket(
          `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/runs/${run}?after=${cursor}`,
        );
        let expired = false;
        ws.onmessage = (e) => {
          if (!alive) return;
          const frame = JSON.parse(e.data);
          if (frame.type === "CURSOR_EXPIRED") {
            cursor = 0;
            expired = true;
            ws?.close();
          } else if (frame.stream_seq != null) {
            cursor = Math.max(cursor, frame.stream_seq);
            schedule();
          } else if (frame.type === "PRICE_UPDATE")
            useStore
              .getState()
              .price(frame.payload.instrument_id, frame.payload.ltp);
        };
        ws.onclose = () => {
          if (alive) retry = setTimeout(() => void connect(expired), 350);
        };
      } catch {
        if (alive) retry = setTimeout(() => void connect(true), 1000);
      }
    }
    void connect(true);
    return () => {
      alive = false;
      clearTimeout(refreshTimer);
      clearTimeout(retry);
      ws?.close();
    };
  }, [run]);
  return { snapshot: snapshot?.run_id === run ? snapshot : null, error };
}
