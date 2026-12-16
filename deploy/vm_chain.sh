#!/usr/bin/env bash
# Runs on the GPU machine. "smoke" does three films end to end; "full" does the
# corpus. Each step must succeed before the next starts.
#   bash deploy/vm_chain.sh smoke|full
set -euo pipefail
MODE=${1:?smoke or full}
case "$MODE" in smoke|full) ;; *) echo "unknown mode $MODE" >&2; exit 2 ;; esac
export PATH="$HOME/.local/bin:$PATH"
cd ~/clipforge
PY=(uv run --no-sync python -m)
MEDIA=/home/clipforge/media
RUN=/home/clipforge/run-$MODE
step() { echo "== $(date -u +%H:%M:%S) $*"; }

if [ "$MODE" = smoke ]; then
  step fetch;    "${PY[@]}" clipforge.corpus fetch "$MEDIA" --workers 3 --limit 3
  step ingest;   "${PY[@]}" clipforge.pipeline ingest "$MEDIA" "$RUN" --workers 3 --limit 3
  step features; "${PY[@]}" clipforge.pipeline features "$RUN" --batch 256
  step plant;    "${PY[@]}" clipforge.plant make "$MEDIA" "$RUN" --n 10 --workers 4
  "${PY[@]}" clipforge.plant features "$RUN" --workers 4
else
  step fetch;    "${PY[@]}" clipforge.corpus fetch "$MEDIA" --workers 8
  # The same eight films with one worker and with eight, for the scaling numbers.
  FIRST8=$(head -8 data/sources.jsonl | python3 -c "import json,sys;print(','.join(json.loads(l)['id'] for l in sys.stdin))")
  step scale-1;  "${PY[@]}" clipforge.pipeline ingest "$MEDIA" "$RUN-scale1" --workers 1 --ids "$FIRST8"
  step scale-8;  "${PY[@]}" clipforge.pipeline ingest "$MEDIA" "$RUN-scale8" --workers 8 --ids "$FIRST8"
  step ingest;   "${PY[@]}" clipforge.pipeline ingest "$MEDIA" "$RUN" --workers 8
  step features; "${PY[@]}" clipforge.pipeline features "$RUN" --batch 256
  step bench;    "${PY[@]}" clipforge.pipeline bench "$RUN"
  step plant;    "${PY[@]}" clipforge.plant make "$MEDIA" "$RUN" --n 500 --workers 8
  "${PY[@]}" clipforge.plant features "$RUN" --workers 8
fi
step labels;   "${PY[@]}" clipforge.labels choose "$RUN"
step previews; "${PY[@]}" clipforge.previews "$MEDIA" "$RUN" --workers 8
cp -r data/labels "$RUN/labels"
uv run --no-sync python -c "import torch,json,platform;print(json.dumps({'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'python':platform.python_version()}))" > "$RUN/vm.json"
step package
if [ "$MODE" = full ]; then
  cp "$RUN-scale1/ingest-1w.json" "$RUN/scale-1w.json"
  cp "$RUN-scale8/ingest-8w.json" "$RUN/scale-8w.json"
fi
tar -C "$RUN" --exclude=audio -cf "/home/clipforge/results-$MODE.tar" .
step done
