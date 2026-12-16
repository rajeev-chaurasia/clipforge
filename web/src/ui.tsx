import type { ReactNode } from "react";
import type { Decision } from "./api";

export const DECISIONS: Record<Decision, { label: string; tone: string }> = {
  keep: { label: "Kept", tone: "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30" },
  duplicate: { label: "Duplicate", tone: "bg-amber-500/15 text-amber-300 ring-amber-500/30" },
  low_information: { label: "Low information", tone: "bg-rose-500/15 text-rose-300 ring-rose-500/30" },
};

export const REASONS: Record<string, string> = {
  blank: "Blank frames",
  blurry: "Too blurry",
  static_silent: "Still and silent",
  leader: "Film leader",
  still: "Still image",
};

export function Badge({ decision }: { decision: Decision }) {
  const d = DECISIONS[decision];
  return (
    <span className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ${d.tone}`}>
      {d.label}
    </span>
  );
}

export function time(s: number): string {
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
}

export function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-2xl bg-zinc-900 ring-1 ring-zinc-800 ${className}`}>{children}</div>;
}

export function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <Panel className="px-5 py-4">
      <div className="text-sm text-zinc-400">{label}</div>
      <div className="mt-1 text-3xl font-semibold tracking-tight">{value}</div>
      {note && <div className="mt-1 text-xs text-zinc-500">{note}</div>}
    </Panel>
  );
}
