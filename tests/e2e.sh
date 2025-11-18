#!/usr/bin/env bash
set -euo pipefail

# Simple end-to-end test: create tiny dataset, run runner, then evaluate, and validate output JSON.

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
WORK_DIR="$ROOT_DIR/tests/tmp_data"
mkdir -p "$WORK_DIR"

DOCS="$WORK_DIR/docs.txt"
QUERIES="$WORK_DIR/queries.txt"
GT="$WORK_DIR/gt.tsv"

cat > "$DOCS" <<'DOCS'
doc0	The quick brown fox
doc1	A fast brown fox jumps
doc2	Slow turtle walks
DOCS

# queries: qid\tquery
cat > "$QUERIES" <<'QUERIES'
q0	quick fox
q1	turtle
QUERIES

# ground truth: qid\tdocid
cat > "$GT" <<'GT'
q0	doc0
q1	doc2
GT

OUTDIR="$WORK_DIR/out"
mkdir -p "$OUTDIR"

echo "Running runner to build embeddings..."
uv run "$ROOT_DIR/runner.py" --input "$DOCS" --out-dir "$OUTDIR" --batch-size 2 --preload none

echo "Running evaluate..."
PY_OUT=$(uv run "$ROOT_DIR/evaluate.py" --queries "$QUERIES" --data-dir "$OUTDIR" --gt "$GT" --top-k 2 --batch-size 2)

echo "Evaluate output:"
echo "$PY_OUT"

# quick JSON checks using python -c
uv run python - <<PY
import json

o = json.loads("""$PY_OUT""")
assert 'metrics' in o, 'missing metrics'
assert 'e2e_seconds' in o, 'missing e2e_seconds'
print("E2E test passed: metrics present")
PY


echo "Cleaning up test data"
rm -rf "$WORK_DIR"

echo "All good."
