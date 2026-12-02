import type { Metadata } from "next";
import Link from "next/link";
import { Activity, Gauge, GitCompareArrows } from "lucide-react";
import "./globals.css";

export const metadata: Metadata = {
  title: "QuickSim | Quantitative Dark-Store SLA Simulator & MILP Optimizer",
  description:
    "100k+ path Numba Monte Carlo SLA simulator, calibrated LightGBM/PyTorch surrogate with live SHAP, and MILP rider rebalancer.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#070b14] text-slate-100 antialiased">
        <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#0b1120]/90 backdrop-blur-md">
          <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
            <Link href="/" className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/15 ring-1 ring-cyan-400/40">
                <Activity className="h-4 w-4 text-cyan-400" />
              </div>
              <div>
                <span className="text-base font-semibold tracking-tight text-white">
                  QuickSim
                </span>
                <span className="ml-2 hidden rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider text-cyan-300 sm:inline-block">
                  Monte Carlo + MILP
                </span>
              </div>
            </Link>

            <nav className="flex items-center gap-1 sm:gap-2">
              <Link
                href="/"
                className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium text-slate-300 transition hover:bg-slate-800/80 hover:text-white"
              >
                <Activity className="h-4 w-4 text-cyan-400" />
                <span>Command Center</span>
              </Link>
              <Link
                href="/benchmarks"
                className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium text-slate-300 transition hover:bg-slate-800/80 hover:text-white"
              >
                <Gauge className="h-4 w-4 text-amber-400" />
                <span>Benchmarks & ML</span>
              </Link>
              <Link
                href="/optimizer"
                className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium text-slate-300 transition hover:bg-slate-800/80 hover:text-white"
              >
                <GitCompareArrows className="h-4 w-4 text-emerald-400" />
                <span>MILP Optimizer</span>
              </Link>
            </nav>
          </div>
        </header>
        <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">{children}</main>
      </body>
    </html>
  );
}
