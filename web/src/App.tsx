import { Clapperboard, Gauge, LayoutGrid, ListChecks } from "lucide-react";
import { useState } from "react";
import { Clips } from "./Clips";
import { Overview } from "./Overview";
import { Review } from "./Review";

type View = "overview" | "clips" | "review";
const NAV = [
  { view: "overview", label: "Dataset", Icon: Gauge },
  { view: "clips", label: "Clips", Icon: LayoutGrid },
  { view: "review", label: "Review", Icon: ListChecks },
] as const;

export default function App() {
  const [view, setView] = useState<View>(
    (new URLSearchParams(window.location.search).get("view") as View) ?? "overview",
  );
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-zinc-800 bg-zinc-950/85 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
          <div className="flex items-center gap-2.5 text-lg font-semibold tracking-tight">
            <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-sky-500 to-violet-500"><Clapperboard className="h-5 w-5" /></span>
            ClipForge
          </div>
          <nav className="flex gap-1">
            {NAV.map(({ view: v, label, Icon }) => (
              <button key={v} type="button" onClick={() => setView(v)}
                      className={`flex items-center gap-2 rounded-xl px-3.5 py-2 text-sm font-medium ${view === v ? "bg-zinc-800 text-white" : "text-zinc-400 hover:text-white"}`}>
                <Icon className="h-4 w-4" />{label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="px-6">
        {view === "overview" && <Overview />}
        {view === "clips" && <Clips />}
        {view === "review" && <Review />}
      </main>
    </div>
  );
}
