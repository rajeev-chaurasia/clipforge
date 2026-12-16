import { useEffect, useState } from "react";
import { api, type Overview as Data } from "./api";
import { DECISIONS, Panel, REASONS, Stat } from "./ui";

const SPLITS = ["train", "val", "test"] as const;
const SPLIT_TONE = { train: "bg-sky-400", val: "bg-violet-400", test: "bg-fuchsia-400" };

export function Overview() {
  const [d, setD] = useState<Data | null>(null);
  useEffect(() => void api.overview().then(setD), []);
  if (!d) return null;
  const total = Object.values(d.split_hours).reduce((a, b) => a + b, 0);
  return (
    <div className="mx-auto max-w-6xl py-10">
      <h1 className="text-2xl font-semibold tracking-tight">Dataset</h1>
      <p className="mt-1 text-zinc-400">Public-domain films cut into candidate clips, filtered and split.</p>
      <div className="mt-6 grid grid-cols-4 gap-4">
        <Stat label="Source films" value={d.films.toLocaleString()} />
        <Stat label="Hours of video" value={d.hours.toFixed(1)} />
        <Stat label="Candidate clips" value={d.candidates.toLocaleString()} />
        <Stat label="Clips kept" value={(d.decisions.keep ?? 0).toLocaleString()}
              note={`${(total).toFixed(1)} hours across the splits`} />
      </div>
      <div className="mt-4 grid grid-cols-2 gap-4">
        <Panel className="p-6">
          <h2 className="font-semibold">Filter decisions</h2>
          <div className="mt-4 space-y-3">
            {(Object.keys(DECISIONS) as (keyof typeof DECISIONS)[]).map((k) => {
              const n = d.decisions[k] ?? 0;
              return (
                <div key={k}>
                  <div className="flex justify-between text-sm"><span>{DECISIONS[k].label}</span>
                    <span className="text-zinc-400">{n.toLocaleString()}</span></div>
                  <div className="mt-1 h-2 rounded-full bg-zinc-800">
                    <div className={`h-2 rounded-full ${k === "keep" ? "bg-emerald-400" : k === "duplicate" ? "bg-amber-400" : "bg-rose-400"}`}
                         style={{ width: `${(100 * n) / d.candidates}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
          <div className="mt-5 flex flex-wrap gap-2 text-xs text-zinc-400">
            {Object.entries(d.reasons).map(([r, n]) => (
              <span key={r} className="rounded-full bg-zinc-800 px-2.5 py-1">{REASONS[r] ?? r}: {n}</span>
            ))}
          </div>
        </Panel>
        <Panel className="p-6">
          <h2 className="font-semibold">Splits</h2>
          <p className="mt-1 text-sm text-zinc-400">Whole films go to one split, with films that share footage kept together.</p>
          <div className="mt-5 flex h-3 overflow-hidden rounded-full">
            {SPLITS.map((s) => <div key={s} className={SPLIT_TONE[s]} style={{ width: `${(100 * (d.split_hours[s] ?? 0)) / total}%` }} />)}
          </div>
          <div className="mt-4 grid grid-cols-3 gap-3">
            {SPLITS.map((s) => (
              <div key={s}>
                <div className="flex items-center gap-2 text-sm capitalize"><span className={`h-2.5 w-2.5 rounded-full ${SPLIT_TONE[s]}`} />{s}</div>
                <div className="mt-1 text-xl font-semibold">{(d.split_hours[s] ?? 0).toFixed(1)} h</div>
              </div>
            ))}
          </div>
          <div className="mt-6 text-sm text-zinc-400">Review: {d.reviewed} of {d.to_review} clips labeled</div>
        </Panel>
      </div>
    </div>
  );
}
