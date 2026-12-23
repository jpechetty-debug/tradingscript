"use client";
import { useEffect, useRef } from "react";
import {
  CandlestickSeries,
  createChart,
  ColorType,
  UTCTimestamp,
  Time,
} from "lightweight-charts";
import { Bar } from "../lib/api";
export default function Chart({ bars }: { bars: Bar[] }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!host.current || !bars.length) return;
    const chart = createChart(host.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: "#101c22" },
        textColor: "#a2b7bd",
      },
      grid: {
        vertLines: { color: "#203038" },
        horzLines: { color: "#203038" },
      },
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        tickMarkFormatter: (v: Time) =>
          new Date(Number(v) * 1000).toLocaleTimeString("en-GB", {
            timeZone: "Asia/Kolkata",
            hour: "2-digit",
            minute: "2-digit",
          }),
      },
      localization: {
        timeFormatter: (v: Time) =>
          new Date(Number(v) * 1000).toLocaleTimeString("en-GB", {
            timeZone: "Asia/Kolkata",
          }),
      },
    });
    const series = chart.addSeries(CandlestickSeries, {
      upColor: "#63dec0",
      downColor: "#f19780",
      borderVisible: false,
      wickUpColor: "#63dec0",
      wickDownColor: "#f19780",
    });
    series.setData(
      bars.map((b) => ({
        time: (Date.parse(b.bar_end_utc) / 1000) as UTCTimestamp,
        open: +b.open,
        high: +b.high,
        low: +b.low,
        close: +b.close,
      })),
    );
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [bars]);
  return (
    <>
      <div className="chart" ref={host}>
        {!bars.length && <p>Waiting for the first completed bar.</p>}
      </div>
      <small>
        TradingView Lightweight Charts™ · © 2025{" "}
        <a href="https://www.tradingview.com/">TradingView, Inc.</a>
      </small>
    </>
  );
}
