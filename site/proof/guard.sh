#!/usr/bin/env bash
# Guard for the front-end optimization loop: build, type-check, test, lint, serve with the production headers
# (wrangler pages dev reads public/_headers), screenshot and measure, then compare with the baseline.
#   bash proof/guard.sh baseline       # make the baseline from the current commit
#   bash proof/guard.sh <label>        # one candidate; prints the verdict JSON; exit 1 on FAIL
# A candidate that FAILs must be reverted (git checkout -- . && git clean -fd site/src site/public site/proof).
set -uo pipefail
cd "$(dirname "$0")/.."
LABEL=$1
LOOP=${LOOP_DIR:-/tmp/site-loop}
OUT=$LOOP/$LABEL
PY=${PY:-python3}
# A free port per run, so a server left by an earlier run can never answer for this one.
PORT=${PORT:-$($PY -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')}
rm -rf "$OUT"; mkdir -p "$OUT"
fail() { echo "{\"label\": \"$LABEL\", \"verdict\": \"FAIL\", \"problems\": [\"$1\"]}" | tee "$OUT/verdict.json"; exit 1; }

npm run build > "$OUT/build.log" 2>&1 || fail "build failed (see $OUT/build.log)"
npm run check > "$OUT/check.log" 2>&1 || fail "astro check failed (see $OUT/check.log)"
npx vitest run > "$OUT/test.log" 2>&1 || fail "vitest failed (see $OUT/test.log)"
npm run lint > "$OUT/lint.log" 2>&1
grep -c " error " "$OUT/lint.log" > "$OUT/lint_errors" || true

# Own process group: wrangler starts workerd as a child, and the whole group must stop when this script ends.
setsid npx wrangler pages dev dist --port "$PORT" --ip 127.0.0.1 > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill -TERM -- -$SERVER 2>/dev/null' EXIT
for _ in $(seq 60); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; sleep 1; done
node proof/snap.mjs "http://127.0.0.1:$PORT" "$OUT" > "$OUT/snap.log" 2>&1 || fail "screenshots or smoke run failed (see $OUT/snap.log)"

if [ "$LABEL" = baseline ]; then
  echo "{\"label\": \"baseline\", \"verdict\": \"BASELINE\", \"dir\": \"$OUT\"}" | tee "$OUT/verdict.json"
  exit 0
fi
$PY proof/compare.py "$LOOP/baseline" "$OUT" | tee "$OUT/verdict.json"
grep -q '"verdict": "PASS"' "$OUT/verdict.json"
