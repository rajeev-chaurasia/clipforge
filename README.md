# ClipForge

Turns a folder of long videos into a curated clip dataset. ClipForge cuts each
film at its shot boundaries, samples frames at exact timestamps, extracts the
sound, and embeds every clip with CLIP. It then drops near-duplicates and clips
with nothing to learn from, splits what is left by source film, and writes a
Parquet manifest. A review console shows every decision and collects labels.

![The dataset after filtering](docs/screenshots/dataset.png)

| Every candidate clip and its decision | Same footage, grouped, best clip kept |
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
  Clips that are mostly blank, too blurred, or still and silent are dropped with
  their reason. Every threshold is in `config/filters.yaml`.
- **Splits and manifest.** Films that share footage are joined, and whole
  films go to train, validation or test by hours, so no film and no group of
  near-duplicates spans two splits. The manifest holds one row per candidate
  clip: source, exact times, frame files, features, hashes, the embedding, the
  decision with its reasons, and the split.
- **Review.** A FastAPI service and a React, TypeScript and Tailwind console in
  `web/` show the dataset, every clip with its frames, preview and duplicate
  group, and a keyboard-driven labeling queue.
- **Compute.** The full run used one NVIDIA L4 machine on Google Cloud, created
  with Terraform from `deploy/terraform` and deleted afterwards.

## Data and scoring

The corpus is public-domain films from the Internet Archive's Prelinger
collection, chosen in a fixed shuffled order until their running time passed
40 hours (`data/sources.jsonl` lists each file with its SHA-1). The videos are
not in the repository; `python -m clipforge.corpus fetch` downloads and checks
them.

For the filters, 300 candidate clips were drawn at random before any filter
ran. Gemini (`gemini-3.8-flash` on Vertex AI) gave each one a first-pass label
from its frames and its nearest neighbours, and each label was then accepted
or corrected in the console. Thresholds were tuned on 100 of these clips; the
other 200 were scored once. Duplicate detection is scored on clips not labeled
low-information, since those are dropped first.

Planted copies give a second check that needs no labels: 500 clips were copied
out of their films re-encoded at low quality, cropped, brightened, trimmed or
partly covered, and the filter has to find each copy's original among all
candidates.

## Results

<!-- results:start -->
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
