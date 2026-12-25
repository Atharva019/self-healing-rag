#!/usr/bin/env bash
# Run from the repository root with the Python environment active.
set -euo pipefail

model=qwen3:4b-rag-instruct
export EVAL_OLLAMA_URL="${EVAL_OLLAMA_URL:-http://127.0.0.1:11434}"
export ANONYMIZED_TELEMETRY=False OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
export OLLAMA_TIMEOUT_SECONDS=300
OLLAMA_HOST="$EVAL_OLLAMA_URL" ollama show "$model" >/dev/null

mkdir -p data
out=$(mktemp -d data/eval-XXXXXXXX)
echo "Saving results in $out"
python -m pytest -q | tee "$out/tests.log"

server=$(docker run --rm -d -p 127.0.0.1::6333 qdrant/qdrant:v1.16.3)
trap 'docker stop "$server" >/dev/null' EXIT
address=$(docker port "$server" 6333/tcp)
export EVAL_QDRANT_URL="http://$address"
curl -fsS --retry 10 --retry-all-errors --retry-delay 1 "$EVAL_QDRANT_URL/readyz" >/dev/null

python -m evals.live_smoke --model "$model" | tee "$out/smoke.log"
python -u -m evals.run --model "$model" --timeout 300 --out "$out" | tee "$out/run.log"
python -m evals.scale --out "$out" | tee "$out/scale.log"
python -m evals.memory | tee "$out/memory.log"
docker stats --no-stream "$server" | tee "$out/docker.log"

{
    echo "# Qwen evaluation"
    echo
    echo "## All four answer modes"
    echo
    python -m evals.report "$out/answers.csv"
    echo
    python -m evals.compare evals/results/qwen-pre-fix-68.csv "$out/answers.csv"
    for file in retrieval.csv stress-retrieval.csv; do
        echo
        echo "## $file baseline"
        echo
        python -m evals.report "evals/results/$file"
        echo
        echo "## $file current"
        echo
        python -m evals.report "$out/$file"
    done
} | tee "$out/comparison.md"
echo "Report saved to $out/comparison.md"
