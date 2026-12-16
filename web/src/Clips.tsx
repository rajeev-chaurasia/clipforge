import { X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type Clip } from "./api";
import { Badge, Panel, REASONS, time } from "./ui";

const FILTERS = [["", "All"], ["keep", "Kept"], ["duplicate", "Duplicates"], ["low_information", "Low information"]];

function Detail({ id, close }: { id: string; close: () => void }) {
  const [c, setC] = useState<(Clip & { group: Clip[] }) | null>(null);
  useEffect(() => void api.clip(id).then(setC), [id]);
  if (!c) return null;
  const facts = [
    ["Source", `${c.source_title}, ${time(c.start_s)} to ${time(c.end_s)}`],
    ["Length", `${c.duration_s.toFixed(1)} s`],
    ["Motion", c.motion.toFixed(2)],
    ["Sharpness", Math.round(c.sharpness).toLocaleString()],
    ["Blank frames", `${Math.round(c.blank_frac * 100)}%`],
    ["Silence", `${Math.round(c.silence_ratio * 100)}%`],
    ["Split", c.split ?? "none"],
  ];
  return (
    <div className="fixed inset-0 z-30 flex justify-end bg-black/60" onClick={close}>
      <div className="h-full w-[620px] overflow-y-auto bg-zinc-950 p-6 ring-1 ring-zinc-800" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between">
          <div>
            <Badge decision={c.decision} />
            <h2 className="mt-2 text-lg font-semibold">{c.source_title}</h2>
          </div>
          <button type="button" onClick={close} aria-label="Close" className="text-zinc-400 hover:text-white"><X /></button>
        </div>
        {c.preview ? (
          <video src={c.preview} controls autoPlay muted className="mt-4 w-full rounded-xl" />
        ) : (
          <img src={c.thumb} alt="" className="mt-4 w-full rounded-xl" />
        )}
        <div className="mt-3 grid grid-cols-3 gap-2">
          {c.frames.map((f, i) => (
            <figure key={f}><img src={f} alt="" className="rounded-lg" />
              <figcaption className="mt-1 text-xs text-zinc-500">{time(c.frame_times_s[i])}</figcaption></figure>
          ))}
        </div>
        {c.reasons.length > 0 && <p className="mt-4 text-sm text-rose-300">{c.reasons.map((r) => REASONS[r] ?? r).join(", ")}</p>}
        <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-2 text-sm">
          {facts.map(([k, v]) => (<div key={k} className="flex justify-between border-b border-zinc-800 py-1.5"><dt className="shrink-0 pr-4 text-zinc-400">{k}</dt><dd className="text-right">{v}</dd></div>))}
        </dl>
        {c.group.length > 0 && (
          <>
            <h3 className="mt-6 font-semibold">Same footage ({c.group.length} clips)</h3>
            <div className="mt-3 grid grid-cols-3 gap-2">
              {c.group.map((g) => (
                <figure key={g.clip_id}><img src={g.thumb} alt="" className={`rounded-lg ${g.decision === "keep" ? "ring-2 ring-emerald-400" : "opacity-70"}`} />
                  <figcaption className="mt-1 truncate text-xs text-zinc-500">{g.decision === "keep" ? "Kept" : g.source_title}</figcaption></figure>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export function Clips() {
  const [decision, setDecision] = useState("");
  const [q, setQ] = useState("");
  const [rows, setRows] = useState<Clip[]>([]);
  const [total, setTotal] = useState(0);
  const [open, setOpen] = useState(new URLSearchParams(window.location.search).get("clip") ?? "");
  useEffect(() => {
    api.clips(decision, q, 0).then((r) => { setRows(r.clips); setTotal(r.total); });
  }, [decision, q]);
  const more = () => api.clips(decision, q, rows.length).then((r) => setRows([...rows, ...r.clips]));
  return (
    <div className="mx-auto max-w-7xl py-10">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Clips</h1>
          <p className="mt-1 text-zinc-400">{total.toLocaleString()} clips</p>
        </div>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter by film title" aria-label="Filter by film title"
               className="w-72 rounded-xl bg-zinc-900 px-4 py-2 text-sm ring-1 ring-zinc-800 outline-none focus:ring-sky-500" />
      </div>
      <div className="mt-4 flex gap-2">
        {FILTERS.map(([v, label]) => (
          <button key={v} type="button" onClick={() => setDecision(v)}
                  className={`rounded-full px-3.5 py-1.5 text-sm ${decision === v ? "bg-sky-500 text-white" : "bg-zinc-900 text-zinc-300 ring-1 ring-zinc-800 hover:bg-zinc-800"}`}>{label}</button>
        ))}
      </div>
      <div className="mt-6 grid grid-cols-5 gap-4">
        {rows.map((c) => (
          <button key={c.clip_id} type="button" onClick={() => setOpen(c.clip_id)} className="group text-left">
            <Panel className="overflow-hidden">
              <img src={c.thumb} alt="" loading="lazy" className="aspect-[4/3] w-full object-cover transition group-hover:opacity-80" />
              <div className="space-y-1.5 p-3">
                <div className="flex items-center justify-between"><Badge decision={c.decision} /><span className="text-xs text-zinc-500">{c.duration_s.toFixed(1)} s</span></div>
                <div className="truncate text-sm text-zinc-300">{c.source_title}</div>
              </div>
            </Panel>
          </button>
        ))}
      </div>
      {rows.length < total && (
        <div className="mt-6 text-center"><button type="button" onClick={more} className="rounded-xl bg-zinc-900 px-5 py-2 text-sm ring-1 ring-zinc-800 hover:bg-zinc-800">Show more</button></div>
      )}
      {open && <Detail id={open} close={() => setOpen("")} />}
    </div>
  );
}
