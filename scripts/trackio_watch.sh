#!/usr/bin/env bash
# Near-live trackio for Modal training runs (the free HF plan has no live trackio Space).
# Every INTERVAL seconds: fetch each run's metrics.jsonl from Volume tiny-voca-runs, feed the new
# lines into trackio (scripts/trackio_feed.py --incremental), then sync the project to the static
# Space abdullah/tiny-voca-ar-tracker. A run that does not exist yet is skipped.
#
#   scripts/trackio_watch.sh tiny-voca-ar-v2 v2-base v2-a v2-b        # stops when work/trackio-watch.stop exists
#   INTERVAL=300 MAX_HOURS=12 scripts/trackio_watch.sh ...
set -uo pipefail
cd "$(dirname "$0")/.."
PROJECT=$1; shift
RUNS=("$@")
INTERVAL=${INTERVAL:-600}
MAX_HOURS=${MAX_HOURS:-14}
STOP=work/trackio-watch.stop
PY=.venvs/trackio/bin/python
MODAL=${MODAL:-/home/abdullah/miniconda3/bin/modal}
end=$(( $(date +%s) + MAX_HOURS * 3600 ))
rm -f "$STOP"
while [ ! -e "$STOP" ] && [ "$(date +%s)" -lt "$end" ]; do
  fed=0
  for run in "${RUNS[@]}"; do
    dir="work/release/runs/$run-live"
    if timeout 300 "$MODAL" run scripts/modal_train.py --name "$run" --fetch "$dir" > /dev/null 2>&1 \
        && [ -s "$dir/metrics.jsonl" ]; then
      config=$( [ -f "$dir/recipe.json" ] && cat "$dir/recipe.json" || echo '{}' )
      out=$("$PY" scripts/trackio_feed.py --project "$PROJECT" --name "$run" --metrics "$dir/metrics.jsonl" \
            --incremental --no-sync --config "$config" 2>&1 | grep -E '^(fed|nothing new)' | tail -1)
      echo "[$(date +%H:%M:%S)] $run: $out"
      case "$out" in fed*) fed=1 ;; esac      # 'local only' (from --no-sync) is printed after it, so match the fed line
    fi
  done
  if [ "$fed" = 1 ]; then
    "$PY" -c "import trackio; trackio.sync(project='$PROJECT', space_id='abdullah/tiny-voca-ar-tracker', sdk='static')" \
      > /dev/null 2>&1 && echo "[$(date +%H:%M:%S)] synced $PROJECT" || echo "[$(date +%H:%M:%S)] sync FAILED"
  fi
  sleep "$INTERVAL"
done
echo "[$(date +%H:%M:%S)] watcher stopped"
