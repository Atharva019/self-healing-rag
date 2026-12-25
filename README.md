# Self-Critiquing RAG

Upload a PDF, DOCX, Markdown or text document. Ask a question, watch the draft appear, then inspect the critic’s verdict, citations, grounding score and retry history. The FastAPI app runs locally with Ollama and either embedded Chroma or Qdrant.

[Case study](CASE_STUDY.md) · [Run the full evaluation](#run-the-full-evaluation) · [70-question benchmark](evals/README.md) · [Synthetic policy](evals/policy.md) · [Retrieval results](evals/results/retrieval.csv) · [Local walkthrough](demo/walkthrough.webm)

## Run the local demo

The Compose configuration uses Linux host networking for the app so it can reach Ollama on loopback. Install Docker with Compose and run Ollama on the host. The commands below create a new key file with owner-only permissions. Keep the key private and reuse the file on subsequent starts.

```bash
ollama pull llama3.2:3b
mkdir -p data
(umask 077; python3 - <<'PY'
import json, secrets
with open("data/demo.env", "x") as f:
    print("API_KEYS=" + json.dumps({"demo": secrets.token_urlsafe(32)}), file=f)
PY
)
docker compose --env-file data/demo.env up --build -d
docker compose --env-file data/demo.env logs -f app
```

The first start downloads the CPU models into a named volume. Visit [the demo](http://127.0.0.1:18000), enter the value for `demo` from `data/demo.env`, and load documents. Upload `evals/policy.md` and ask “How much does each additional Pro seat cost?” The answer should be ₹99 per seat per month, with a citation to PLAN-01. Choose maximum quality for retries. Use `docker compose --env-file data/demo.env down` to stop the demo and keep the volumes.

### Native Python and Chroma

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
pip install -r requirements.txt
python -m evals.models
python -m pytest -q
uvicorn app.main:app --env-file data/demo.env --host 127.0.0.1 --port 8000
```

Use the key file above and select the installed generator and critic through `GENERATOR_MODEL` and `CRITIC_MODEL`. See [.env.example](.env.example). Native settings also read an existing `.env`. Set `QDRANT_URL` to a trusted server to select hybrid search. Keep the SQLite data directory paired with its vector store. Switching stores requires a separate directory and reingestion. The Compose deployment uses its own volumes. Pre-authentication documents are preserved with no owner and kept out of authenticated searches. Re-upload them with the appropriate key.

## Run the full evaluation

Use Linux, Bash, Docker, curl and a running Ollama server. Start in the repository root on `dev` with the Python 3.12 environment installed as above. If `ollama list` cannot connect, start `ollama serve` in another terminal. The benchmark uses temporary indexes and generates its own test credentials.

Prepare the local models once. Skip this block if you already have the Hugging Face models cached and the Ollama tag `qwen3:4b-rag-instruct` installed.

```bash
source .venv/bin/activate
python -m evals.models
ollama pull qwen3:4b-instruct
ollama create qwen3:4b-rag-instruct -f evals/qwen4b.Modelfile
```

Run the [complete suite](evals/full.sh) from the repository root.

```bash
source .venv/bin/activate
bash evals/full.sh
```

The script runs pytest, an authenticated live-model smoke test, all 70 questions across seven retrieval configurations and four answer modes, the nine-document stress test and Linux memory checks. It uses a 300-second Ollama request timeout and starts a temporary Qdrant container on a free loopback port. The container stops when the script exits.

Each invocation prints a fresh `data/eval-XXXXXXXX/` directory. Open **`comparison.md`** there for the answer summary, paired changes, regressions and retrieval tables. Check for **70 rows per mode and zero errors** before reporting a complete replay. The retrieval metrics use the 68 questions with labeled sources. The answer CSV includes the final text and full-mode retry traces. Logs include client memory and a separate Docker snapshot.

### Compare saved runs

To inspect a run again, set `run` to the directory printed by the script. These commands read CSV files locally.

```bash
run=data/eval-XXXXXXXX
python -m evals.report "$run/answers.csv" "$run/retrieval.csv" "$run/stress-retrieval.csv"
python -m evals.compare evals/results/qwen-pre-fix-68.csv "$run/answers.csv"
```

Replace the first CSV in the last command with a previous run's `answers.csv` to compare two runs of the same model. The comparison pairs full-mode answers by question ID and lists provider failures separately. Each metric uses only cases scored in both runs. Changes marked **pp** are percentage points. The overall answer report counts provider failures as incorrect. See the [metric definitions](evals/README.md#how-the-metrics-work) for the scoring rules.

## Request path

1. Authentication maps `X-API-Key` to a user. The `API_KEYS` JSON object maps each user ID to a distinct secret. An empty mapping disables data access. Per-user limits default to 10 uploads and 30 queries per minute, shared across regular and streaming queries.
2. Ingestion preserves headings, section IDs, source pages and Markdown tables. It windows oversized prose with overlap. An unsplit table can exceed the target size. DOCX pagination is unavailable, so the file is treated as one logical page.
3. The index filters on the user and committed document IDs. Chroma uses MiniLM embeddings. Qdrant combines those embeddings with BM25 sparse vectors using reciprocal rank fusion. A cross-encoder reranks up to 20 candidates and retains five by default.
4. With reranking, most questions start with the two strongest chunks, then expand to three and finally the shortlist. Detected compound and policy precedence questions use the full shortlist from the start. An unambiguous numeric rule can move its source first. Search reformulations retain the original question. The arithmetic helper reads explicit rupee, percentage, day and run comparisons and makes no payment decisions. The second attempt can offer a direct excerpt. All checked candidates still pass through the critic and citation checks.
5. `POST /query/stream` sends server-sent events, including `draft_token`, `critique_complete` and `result`. **Treat drafts as unverified.** Display only the final result in workflows where an incorrect draft is unacceptable. Fast mode explicitly skips validation. Balanced uses the configured attempt cap unless the caller supplies one. Maximum defaults to three. The browser requests two for balanced.
6. A verified acceptance reports confidence as the mean of the binary positive verdict and NLI entailment. Rejections score zero. Confidence is unavailable in fast mode or during lexical fallback. It is a heuristic. Check the source before relying on an answer.

### API

```bash
# Set RAG_KEY in your shell to the private value for your user.
curl -H "X-API-Key: $RAG_KEY" -F file=@evals/policy.md http://127.0.0.1:18000/ingest
curl -N -H "X-API-Key: $RAG_KEY" -H 'Content-Type: application/json' \
  -d '{"question":"What happens after five failed logins?","response_mode":"maximum"}' \
  http://127.0.0.1:18000/query/stream
```

Use `GET /documents` to find a document ID, pass it as optional `document_id` on either query endpoint, and delete it through `DELETE /documents/{document_id}`. Requests with bodies require Content-Length. Query results are cached by user, document IDs and request settings. A cache hit reports `cached: true` and includes the original trace. The in-memory rate limiter and 32-entry cache assume a single worker.

## Retrieval benchmark

The same 70 questions, 13 sections including the introduction and warm MiniLM query embeddings were used throughout. Two questions have no source, leaving 68 scored for retrieval. Times include storage and optional CPU reranking. The reranker used two CPU threads while a local answer evaluation was running. These measurements describe a small local index.

| Search | Hit@1 | Hit@5 | Section coverage@5 | Mean ms |
|---|---:|---:|---:|---:|
| Original Chroma, 500/50 windows | 54.4% | 100% | 100% | 7.84 |
| Chroma, 120/12 windows | 83.8% | 100% | 99.3% | 5.47 |
| Chroma, structured | 75.0% | 97.1% | 95.6% | 5.98 |
| Qdrant, dense | 75.0% | 97.1% | 95.6% | 3.40 |
| Qdrant, hybrid | 89.7% | 97.1% | 97.1% | 3.06 |
| Chroma, reranked | 92.6% | 97.1% | 97.1% | 1,267.87 |
| Qdrant, hybrid and reranked | 92.6% | 97.1% | 97.1% | 1,235.49 |

Hybrid search moved a correct section to first place on 61 of 68 questions, up from 51 with dense search. Reranking reached 63. The original four windows fit entirely inside five results, so **the plan’s top-five improvement target was not met**. Section overlap counts partial windows. The new index missed AGENT-01 on Q65 and DATA-01 on Q70.

### Source-disambiguation stress test

The original policy has only four baseline windows, making its top-five hit rate a ceiling. A supplementary stress test uses the same 70 questions with an explicit Nexora company context and eight deliberately similar synthetic policies. Each document is labeled by company. A hit requires the correct Nexora document and section. The index contains 117 structured chunks across nine documents.

| Search | Hit@1 | Hit@5 | Section coverage@5 | Mean ms |
|---|---:|---:|---:|---:|
| Original Chroma windows | 64.7% | 95.6% | 94.1% | 3.90 |
| Chroma structured | 66.2% | 94.1% | 91.9% | 4.54 |
| Qdrant dense | 66.2% | 94.1% | 91.9% | 1.89 |
| Qdrant hybrid | 85.3% | 97.1% | 96.3% | 2.38 |
| Qdrant hybrid and reranked | 92.6% | 98.5% | 98.5% | 764.96 |

Full retrieval increased top-five hits from 65 to 67 of 68 sourced questions in this separate experiment. Hybrid alone improved top-one hits from 45 to 58 of 68 relative to structured dense search. The [stress CSV](evals/results/stress-retrieval.csv) records the retrieved source identities. This controlled test measures near-duplicate source disambiguation rather than generalization to unrelated policy collections.

The isolated Chroma client occupied 108.8 MiB RSS. The Qdrant client occupied 94.0 MiB RSS plus a separate Docker server observed at about 39 MiB during evaluation. The [benchmark guide](evals/README.md) explains what these numbers include. Set `RERANKER_MODEL` to an empty string to skip CPU reranking for a latency-sensitive test.

## Answer evaluation

### Historical Qwen comparison

The [earlier Qwen run](evals/results/qwen-intermediate-27.csv) and the [later partial run](evals/results/qwen-pre-fix-68.csv) both used `qwen3:4b-rag-instruct` before the fixes in `aa9e932`. On Q1–27, full-mode correctness rose from **19/27 to 22/27**. Q8, Q12, Q16 and Q19 improved. Q25 regressed at the exact 500-run boundary.

| Full-mode metric | Matched cases | Earlier | Later | Change |
|---|---:|---:|---:|---:|
| Correct | 27 | 70.4% | 81.5% | +11.1 pp |
| Refused | 27 | 18.5% | 11.1% | −7.4 pp |
| Citation support | 21 | 100.0% | 100.0% | 0.0 pp |
| Mean NLI | 21 | 96.8% | 97.9% | +1.1 pp |
| Mean final seconds | 27 | 21.09 | 14.03 | −7.06 |

The later run recorded 56 correct full-mode answers across 68 attempted questions. Q68 timed out and Q69–70 were absent, leaving **67 completed cases** for a future paired comparison. The full 70-question result for the latest fixes is pending.

```bash
python -m evals.compare evals/results/qwen-intermediate-27.csv evals/results/qwen-pre-fix-68.csv
```

### Historical Llama comparison

The first complete local replay used Llama 3.2 3B for both generator and critic. Each question has four measured stopping rules. These results come from the intermediate pipeline before the quantitative rule matcher and the subsequent prompt and entailment changes.

| Mode | Correct | Citation support | Mean NLI | Refusal or deferral Q63–67 | Adversarial Q68–70 | Refused | Mean final seconds | LLM calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No critic | 54.3% | 81.8% | 81.4% | 60% | 66.7% | 21.4% | 2.11 | 1.00 |
| Critic, one attempt | 35.7% | 80.6% | 81.6% | 60% | 66.7% | 55.7% | 4.29 | 2.00 |
| Critic, three attempts | 47.1% | 77.5% | 84.5% | 80% | 66.7% | 42.9% | 12.01 | 4.70 |
| Full | 42.9% | 100% | 94.6% | 80% | 66.7% | 50% | 13.03 | 4.97 |

Full validation raised mean NLI support across scored answers from 81.4% to 94.6% at 10.92 additional seconds per query. It also rejected many correct drafts, reducing correctness and answer coverage. This is an experiment result, with the scoring denominators and limitations documented in [the evaluation guide](evals/README.md).

A targeted replay of 11 numerical cases after adding explicit bounds improved full-mode correctness from zero to four cases, including the exact 99.0% credit boundary. It still refused five and returned a false calculation in one answer. Subsequent regression checks now reject false arithmetic and conflicting eligibility decisions.

The complete intermediate [70-question CSV](evals/results/llama3.2-70.csv) and [11-question numeric replay](evals/results/llama3.2-bounds-11.csv) are available independently. Correctness was recalculated with the updated fact checks while original model text, NLI values, and timings were retained. The latest source revision requires a further complete model replay before assigning it these scores.

## Operational limits

- Run on trusted loopback. The local Qdrant port has no independent authentication. Use a TLS gateway, request limits and a shared limiter before exposing this service to a network. Remote LLM providers receive the submitted evidence if explicitly configured.
- An SQLite transaction and compensating vector deletion handle failed writes. A process crash or failed cleanup can leave unreachable vectors. Queries require a committed record for the same owner. Keep backups of both stores.
- File and prompt checks reduce risk. They do not sandbox document parsers or guarantee resistance to prompt injection. Retrieved content and rejected drafts are visible to the authenticated owner in diagnostics.
- Model failures and missing qualifiers remain possible. If NLI weights are missing the application uses lexical overlap for diagnostics and relies on the LLM critic. The benchmark requires real NLI.
