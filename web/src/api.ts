export type Decision = "keep" | "duplicate" | "low_information";

export interface Clip {
  clip_id: string;
  source_id: string;
  source_title: string;
  start_s: number;
  end_s: number;
  duration_s: number;
  frame_times_s: number[];
  brightness: number;
  contrast: number;
  sharpness: number;
  motion: number;
  blank_frac: number;
  loudness_db: number;
  silence_ratio: number;
  decision: Decision;
  reasons: string[];
  duplicate_of: string | null;
  duplicate_group: string;
  split: string | null;
  thumb: string;
  frames: string[];
  preview: string | null;
}

export interface Overview {
  films: number;
  hours: number;
  candidates: number;
  decisions: Record<string, number>;
  reasons: Record<string, number>;
  split_hours: Record<string, number>;
  reviewed: number;
  to_review: number;
}

export interface Label {
  label: Decision;
  same_footage: string[];
  low_reason: string | null;
}

export interface ReviewItem extends Clip {
  set: "dev" | "test";
  suggested: Label | null;
  label: Label | null;
  neighbours: (Clip & { cosine: number; phash_distance: number })[];
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(`/api${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json()).detail ?? "Request failed");
  return (await r.json()) as T;
}

export const api = {
  overview: () => call<Overview>("/overview"),
  clips: (decision: string, q: string, offset: number) =>
    call<{ total: number; clips: Clip[] }>(
      `/clips?decision=${decision}&q=${encodeURIComponent(q)}&offset=${offset}&limit=60`,
    ),
  clip: (id: string) => call<Clip & { group: Clip[] }>(`/clips/${id}`),
  review: () => call<ReviewItem[]>("/review"),
  save: (id: string, label: Label) => call<Label>(`/review/${id}`, label),
};
