import { Check, ChevronLeft, ChevronRight, Sparkles } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api, type Decision, type Label, type ReviewItem } from "./api";
import { DECISIONS, Panel, REASONS, time } from "./ui";

const LOW_REASONS = ["blank", "leader", "blurry", "still"];

function describe(l: Label, item: ReviewItem): string {
  if (l.label === "low_information") return `Low information${l.low_reason ? `: ${REASONS[l.low_reason] ?? l.low_reason}` : ""}`;
  if (l.label === "duplicate") {
    const letters = l.same_footage.map((id) => String.fromCharCode(65 + item.neighbours.findIndex((n) => n.clip_id === id)));
    return `Same footage as ${letters.join(", ")}`;
  }
  return "Keep";
}

export function Review() {
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [i, setI] = useState(0);
  const [picked, setPicked] = useState<string[]>([]);
  const [reason, setReason] = useState("blank");
  const [error, setError] = useState("");

  useEffect(() => {
    api.review().then((rows) => {
      setItems(rows);
      const first = rows.findIndex((r) => !r.label);
      setI(first === -1 ? 0 : first);
    });
  }, []);

  const item = items[i];
  useEffect(() => {
    const start = item?.label ?? item?.suggested;
    setPicked(start?.label === "duplicate" ? start.same_footage : []);
    setReason(start?.low_reason ?? "blank");
    setError("");
  }, [item]);

  const save = useCallback(async (label: Label) => {
    if (!item) return;
    try {
      const saved = await api.save(item.clip_id, label);
      setItems((rows) => rows.map((r) => (r.clip_id === item.clip_id ? { ...r, label: saved } : r)));
      setI((n) => Math.min(n + 1, items.length - 1));
    } catch (e) {
      setError((e as Error).message);
    }
  }, [item, items.length]);

  const decide = useCallback((label: Decision) => save({
    label,
    same_footage: label === "duplicate" ? picked : [],
    low_reason: label === "low_information" ? reason : null,
  }), [save, picked, reason]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!item || e.target instanceof HTMLSelectElement) return;
      if (e.key === "Enter" && item.suggested) save(item.suggested);
      else if (e.key === "k") decide("keep");
      else if (e.key === "d" && picked.length) decide("duplicate");
      else if (e.key === "l") decide("low_information");
      else if (e.key === "ArrowRight") setI((n) => Math.min(n + 1, items.length - 1));
      else if (e.key === "ArrowLeft") setI((n) => Math.max(n - 1, 0));
      else if (/^[1-9]$/.test(e.key)) {
        const n = item.neighbours[Number(e.key) - 1];
        if (n) setPicked((p) => (p.includes(n.clip_id) ? p.filter((x) => x !== n.clip_id) : [...p, n.clip_id]));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, items.length, save, decide, picked]);

  if (!item) return null;
  const done = items.filter((r) => r.label).length;
  return (
    <div className="mx-auto max-w-7xl py-8">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Review</h1>
          <p className="mt-1 text-zinc-400">{done} of {items.length} labeled</p>
        </div>
        <div className="flex items-center gap-3">
          <button type="button" aria-label="Previous clip" onClick={() => setI(Math.max(i - 1, 0))} className="rounded-lg p-2 ring-1 ring-zinc-800 hover:bg-zinc-900"><ChevronLeft className="h-4 w-4" /></button>
          <span className="text-sm text-zinc-400">Clip {i + 1}</span>
          <button type="button" aria-label="Next clip" onClick={() => setI(Math.min(i + 1, items.length - 1))} className="rounded-lg p-2 ring-1 ring-zinc-800 hover:bg-zinc-900"><ChevronRight className="h-4 w-4" /></button>
        </div>
      </div>
      <div className="mt-3 h-1.5 rounded-full bg-zinc-800"><div className="h-1.5 rounded-full bg-sky-500" style={{ width: `${(100 * done) / items.length}%` }} /></div>

      <div className="mt-6 grid grid-cols-[1.1fr_1fr] gap-6">
        <Panel className="p-5">
          <div className="flex items-center justify-between text-sm">
            <span className="font-medium">{item.source_title}</span>
            <span className="text-zinc-400">{time(item.start_s)} to {time(item.end_s)}</span>
          </div>
          {item.preview && <video key={item.clip_id} src={item.preview} controls autoPlay muted loop className="mt-3 w-full rounded-xl" />}
          <div className="mt-3 grid grid-cols-3 gap-2">{item.frames.map((f) => <img key={f} src={f} alt="" className="rounded-lg" />)}</div>
          {item.label && <p className="mt-4 flex items-center gap-2 text-sm text-emerald-300"><Check className="h-4 w-4" /> Labeled: {describe(item.label, item)}</p>}
        </Panel>

        <div className="space-y-4">
          {item.suggested && (
            <Panel className="flex items-center justify-between p-4">
              <div className="flex items-center gap-2 text-sm"><Sparkles className="h-4 w-4 text-sky-400" />
                <span className="text-zinc-400">Suggested:</span><span className="font-medium">{describe(item.suggested, item)}</span></div>
              <button type="button" onClick={() => item.suggested && save(item.suggested)} className="rounded-lg bg-sky-500 px-3 py-1.5 text-sm font-semibold text-white hover:bg-sky-400">Accept <kbd className="ml-1 opacity-70">Enter</kbd></button>
            </Panel>
          )}
          <Panel className="p-4">
            <h2 className="text-sm font-semibold">Which of these show the same footage?</h2>
            <p className="text-xs text-zinc-500">The same shot from the same camera setup, even if re-encoded, cropped or trimmed.</p>
            <div className="mt-3 grid grid-cols-4 gap-2">
              {item.neighbours.map((n, k) => (
                <button key={n.clip_id} type="button" onClick={() => setPicked((p) => (p.includes(n.clip_id) ? p.filter((x) => x !== n.clip_id) : [...p, n.clip_id]))}
                        className={`relative overflow-hidden rounded-lg ring-2 ${picked.includes(n.clip_id) ? "ring-amber-400" : "ring-transparent hover:ring-zinc-600"}`}>
                  <img src={n.thumb} alt="" className="aspect-[4/3] w-full object-cover" />
                  <span className="absolute left-1 top-1 rounded bg-black/70 px-1.5 text-xs font-semibold">{String.fromCharCode(65 + k)} <span className="opacity-60">{k + 1}</span></span>
                </button>
              ))}
            </div>
          </Panel>
          <div className="grid grid-cols-3 gap-3">
            <button type="button" onClick={() => decide("keep")} className={`rounded-xl px-4 py-3 text-sm font-semibold ring-1 ${DECISIONS.keep.tone}`}>Keep <kbd className="opacity-60">K</kbd></button>
            <button type="button" disabled={!picked.length} onClick={() => decide("duplicate")} className={`rounded-xl px-4 py-3 text-sm font-semibold ring-1 disabled:opacity-40 ${DECISIONS.duplicate.tone}`}>Duplicate <kbd className="opacity-60">D</kbd></button>
            <button type="button" onClick={() => decide("low_information")} className={`rounded-xl px-4 py-3 text-sm font-semibold ring-1 ${DECISIONS.low_information.tone}`}>Low information <kbd className="opacity-60">L</kbd></button>
          </div>
          <label className="flex items-center gap-3 text-sm text-zinc-400">Low information because
            <select value={reason} onChange={(e) => setReason(e.target.value)} className="rounded-lg bg-zinc-900 px-2 py-1 text-zinc-100 ring-1 ring-zinc-800">
              {LOW_REASONS.map((r) => <option key={r} value={r}>{REASONS[r]}</option>)}
            </select>
          </label>
          {error && <p className="text-sm text-rose-300">{error}</p>}
        </div>
      </div>
    </div>
  );
}
