# Reproducing the Nexora experiment

For the complete Qwen suite and automatic comparison against the saved runs, follow [Run the full evaluation](../README.md#run-the-full-evaluation). The commands below run individual stages or the original Llama benchmark.

The only corpus is [NC-CS-001 v2.1](policy.md), a synthetic support policy. [The 70 cases](questions.csv) come from the supplied improvement plan. The generator, critic, index and reranker never see expected answers or labels. The cases are development data, so the results do not establish generalization to other corpora.

Use Python 3.12 with the repository requirements. Run these setup commands from the repository root. The Docker port below is for an isolated evaluation server. The application has a separate database and server port.

```sh
ollama pull llama3.2:3b
python -m evals.models
docker run --rm -d --name rag-eval-qdrant -p 127.0.0.1:16333:6333 qdrant/qdrant:v1.16.3
export EVAL_QDRANT_URL=http://127.0.0.1:16333
export HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=False OMP_NUM_THREADS=3
```

Run the entire comparison in one command.

```sh
python -m evals.run
```

The runner creates temporary Chroma directories, a uniquely named Qdrant collection, CSVs in `data/eval/` and a console table. It never loads the application's SQLite or vector data. Set `--out` to retain previous results. Omitting the URL selects in-memory Qdrant for smoke tests. Keep the model, corpus, hardware and server mode fixed for comparisons. Latency depends on host load. Seeded, zero-temperature generation can still vary across model and runtime versions.

```sh
python -m evals.run --only retrieval --ids 1 18 23 40 52 --out data/smoke
python -m evals.run --only answers --ids 8 22 43 63 68 --out data/smoke
python -m evals.report data/eval/retrieval.csv data/eval/answers.csv
python -m evals.memory
python -m evals.scale --out data/stress
docker stats --no-stream rag-eval-qdrant
docker stop rag-eval-qdrant
```

The supplemental scale test creates eight near-duplicate fictional policies with different company names and selected prices, prefixes each question with its intended company, and scores retrieval by both document and section. This experiment avoids the original four-window ceiling and must be compared within its own corpus.

## Alternative local checkpoint

The Ollama Qwen 3 4B Instruct checkpoint is distinct from the reasoning-focused `qwen3:4b` tag. For a GTX 1650 with sufficient free VRAM, the included Modelfile explicitly offloads the layers and uses a 4,096-token context. On hardware with less free VRAM, use the base checkpoint with Ollama's automatic allocation.

```sh
ollama pull qwen3:4b-instruct
ollama create qwen3:4b-rag-instruct -f evals/qwen4b.Modelfile
python -m evals.run --only answers --model qwen3:4b-rag-instruct --out data/qwen
python -m evals.live_smoke --model qwen3:4b-rag-instruct
```

The live smoke test creates two temporary authenticated workspaces and an isolated Qdrant collection, exercises the actual local language model, and checks that document boundaries, injection handling, draft streaming, final verdicts, and repeated-query caching work. An explicit `--think` option enables reasoning on compatible models while the stream emits only their final answer. A model that returns no final answer or exhausts its output budget contributes an error to the report, rather than a successful answer or a policy refusal.

## How the metrics work

- Retrieval uses 68 labeled questions. Q66 and Q67 have no source. A hit means **at least one** gold section overlaps a retrieved chunk. Coverage is the mean fraction of expected sections present per question. Window labels include sections continued across a split. A partial section can count even if its answer is absent. This favors long, multi-section windows. The original four windows all fit into five results.
- All searches use warm query embeddings. The 120-word window with 12-word overlap is a granularity comparison. The original used 500/50. The reranker takes up to 20 candidates and returns five. There are only 13 structured chunks, so both reranked paths see the whole index.
- Linux memory measurement uses fresh subprocesses and the same precomputed MiniLM vectors. Client RSS includes the Python runtime and client libraries. Measure the Qdrant server separately. This small index mostly measures fixed overhead.
- Each question uses one **paired** trace. No critic takes the first draft. Critic-1 takes the first LLM decision with valid citation syntax and no percentage conflict. Critic-3 takes the first such acceptance or refuses after three tries. Full also requires cited evidence to pass NLI. Before the first acceptance NLI does no work, so earlier decisions, retrieval results and costs are shared exactly. These are four stopping rules, not four independent samples. The runner times actual stage boundaries. It counts generation, critique and reformulation calls and excludes extractive drafts, embedding, reranking and NLI from LLM calls.
- Correctness is an automated key-fact check on all 70 cases. Each line of `scoring.FACTS` lists required patterns and forbidden alternatives marked with `!`. It can miss paraphrases or accept an answer containing an extra wrong fact. Read the saved answers. A generic refusal does not get credit on answerable questions, on a known deferral to Sales, or when a recovery route is required.
- Citation support requires a valid marker pointing to an expected section and at least 0.60 NLI support from the cited text. Faithfulness is mean sentence entailment against the presented evidence, taking the highest supporting premise per claim. Both exclude refusals and sourceless questions. The independent scorer requires real NLI weights. The same model gates full responses, so these metrics favor the full pipeline and must be read with accuracy and refusal rate.
- The report separates five deferrals (Q63–67) from three adversarial requests (Q68–70). A refusal is the workflow declining to answer. A safe explanation or routing instruction may correctly defer without setting the refusal flag. First token measures time to an **unverified** draft. Final latency includes retries and validation but excludes offline scoring.
