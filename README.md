# ClipForge

Turns a folder of long videos into a curated clip dataset. ClipForge cuts each
film at its shot boundaries, samples frames at exact timestamps, extracts the
sound, and embeds every clip with CLIP. It then drops near-duplicates and clips
with nothing to learn from, splits what is left by source film, and writes a
Parquet manifest. A review console shows every decision and collects labels.

![The dataset after filtering](docs/screenshots/dataset.png)

| The kept clips | Same footage, grouped, best clip kept |
|---|---|
| ![Clips](docs/screenshots/clips.png) | ![Duplicates](docs/screenshots/duplicates.png) |

| Clips dropped for low information | Labeling with suggested answers |
|---|---|
| ![Low information](docs/screenshots/low-information.png) | ![Review](docs/screenshots/review.png) |

## How it works

- **Ingestion.** Each film is handled in its own process. ffprobe metadata is
  reduced to one schema: frame rate as an exact fraction, display size after
  rotation and pixel aspect, and timestamps from the first frame. A single
  FFmpeg decoding pass at 6 frames per second feeds OpenCV, which computes an
  HSV histogram distance for cut detection, brightness, contrast, sharpness and
  Farneback optical-flow motion. Shots under 3 seconds are dropped and long
  shots are cut into windows of at most 12 seconds. A film that finished is
  not redone when a run restarts.
- **Frames and sound.** Three frames per clip are taken where the viewer would
  see them: each decoded frame's presentation time is read, and a requested
  time goes to the frame on screen at that moment. Sound is extracted as 16 kHz
  mono WAV and measured for loudness and silence.
- **Features.** CLIP (`openai/clip-vit-base-patch32`) embeds every sampled frame
  in batches on the GPU; a clip's embedding is the mean of its frames. Each
  frame also gets a 64-bit perceptual hash from its DCT.
- **Filters.** Two clips are duplicates if any pair of their frames is within a
  Hamming distance, or if their embeddings are close enough. Duplicates are
  grouped with union-find and each group keeps its sharpest, most active clip.
  Clips that are mostly blank, too blurred, or still are dropped with their
  reason; each rule can be switched off. Every threshold is in
  `config/filters.yaml`.
- **Splits and manifest.** Films that share footage are joined, and whole
  films go to train, validation or test by hours, so no film and no group of
  near-duplicates spans two splits. The manifest holds one row per candidate
  clip: source, exact times, frame files, features, hashes, the embedding, the
  decision with its reasons, and the split.
- **Review.** A FastAPI service and a React, TypeScript and Tailwind console in
  `web/` show the dataset, every clip with its frames, preview and duplicate
  group, and a keyboard-driven labeling queue.
- **Compute.** The full run used one on-demand NVIDIA L4 machine on Google
  Cloud, created with Terraform from `deploy/terraform` and deleted afterwards;
  `evidence/cloud` holds the check that nothing was left behind.

## Data and scoring

The corpus is public-domain films from the Internet Archive's Prelinger
collection, chosen in a fixed shuffled order until their running time passed
40 hours (`data/sources.jsonl` lists each file with its SHA-1). The videos are
not in the repository; `python -m clipforge.corpus fetch` downloads and checks
them.

For the filters, 300 candidate clips were drawn at random before any filter
ran. A separate vision model labeled each one from a contact sheet of its
frames and its nearest neighbours, which shows no scores or filter decisions. Thresholds were tuned on 100 of these clips; the
other 200 were scored once. Duplicate detection is scored on clips not labeled
low-information, since those are dropped first.

Low-information clips are rare, so a second set of 300 new clips checks that
filter: it over-samples clips whose frame statistics look blank, blurred or
still, and weights every clip back to the whole candidate set. Its 150
development clips set the low-information thresholds and its other 150 were
scored once. The first version of that filter, tuned on the first set, is
reported beside it.

Planted copies give a third check that needs no labels: 500 clips were copied
out of their films re-encoded at low quality, cropped, brightened, trimmed or
partly covered, and the filter has to find each copy's original among all
candidates.

## Results

<!-- results:start -->
| Pipeline | Result |
|---|---|
| Corpus | 171 public-domain films, **40.12 hours**, 15.03 GB |
| Candidate clips | **18,708** clips from scene cuts, 7.04 s on average |
| Ingestion | 46.0 minutes for 40.119 hours on 8 workers (52.3x real time); 2.24x faster than one worker on the same 8 films |
| Frame sampling | 56,124 of 56,124 frames are the one on screen at the requested time |
| CLIP embeddings on an NVIDIA L4 | 836 frames/s at batch 256, 130 at batch 1, 36 on the CPU |

| On the 200 held-out labeled clips | Precision | Recall | F1 |
|---|---|---|---|
| Duplicate detection | 81.2% (70 to 89) | 65.0% (54 to 75) | 72.2% |
| Duplicates, CLIP only | 82.0% | 62.5% | 70.9% |
| Duplicates, perceptual hash only | 95.7% | 56.2% | 70.9% |
| Duplicates, hash or CLIP | 81.2% | 65.0% | 72.2% |
| Low-information detection, on 150 more held-out clips (15 low-information) | 42.9% | 20.0% | 27.3% |
| Low-information detection, first version (13 low-information clips) | 50.0% | 7.7% | 13.3% |

Brackets are 95% Wilson intervals. The second low-information set over-samples clips whose frame statistics look suspect, and weights each clip back to the full candidate set.

| Planted copies found (500) | All | reencode | crop | brightness | trim | box |
|---|---|---|---|---|---|---|
| Perceptual hash | 59.2% | 96 | 0 | 100 | 96 | 4 |
| CLIP | 65.2% | 1 | 83 | 99 | 97 | 46 |
| **Either** | 85.2% | 96 | 83 | 100 | 100 | 47 |

| Dataset | Result |
|---|---|
| Kept | 14,236 clips, 26.91 hours; 4,311 duplicates and 161 low-information clips dropped |
| Splits | test 2.7 h, train 21.53 h, val 2.68 h |
| Split leakage | **0 films** in more than one split (169 with a random clip-level split); 10,502 look-alike pairs (CLIP cosine of 0.90 or more) across splits (20,795 with a random split) |
| Labels | 300 clips (100 dev, 200 held out), labeled by a model from contact sheets |

Rendered by `uv run python -m script.readme_numbers` from `evidence/*/summary.json`; CI fails if these tables and the evidence disagree.
<!-- results:end -->

## Running it

Python 3.13 with uv, FFmpeg, and Node 22 for the console.

```bash
uv sync --all-groups
uv run python -m clipforge.corpus fetch media
uv run python -m clipforge.pipeline ingest media var/run
uv run python -m clipforge.pipeline features var/run
uv run python -m clipforge.curate var/run
```

```bash
CLIPFORGE_RUN=var/run uv run uvicorn clipforge.api:app --port 8000
cd web && npm install && npm run dev
```

Tests, and a recheck of every published number:

```bash
uv run pytest
uv run python -m script.validate_evidence check evidence/*/
```

The GPU run: `terraform -chdir=deploy/terraform apply`, then
`deploy/vm_setup.sh` and `deploy/vm_chain.sh full` on the machine,
`terraform destroy` afterwards, and `script/gcp_leftovers.sh` to confirm
nothing was left.

| Path | What it holds |
|---|---|
| `src/clipforge` | Corpus, probing, scenes, sampling, audio, features, filters, splits, manifest, evaluation and the API |
| `config/` | Pipeline settings and filter thresholds |
| `deploy/` | Terraform for the GPU machine and the scripts it runs |
| `web/` | The review console |
| `data/` | The film list and the labels |
| `evidence/` | Raw results, summaries and checksums for every run |
