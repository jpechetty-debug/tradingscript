import type { ReactNode } from "react";
import "./styles.css";
export const metadata = {
  title: "Nifty 50 · Replay terminal",
  description: "Private synthetic intraday replay",
};
export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
