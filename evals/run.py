"""Run the fixed local policy benchmark without reading the application's index or .env."""
import argparse
import csv
import json
import os
import re
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from app.config import Settings
from app.ingestion.chunking import TextChunk, recursive_chunks
from app.ingestion.loaders import load_document
from app.rag.clients import NLIValidator, OllamaClient
from app.rag.workflow import REFUSAL, CriticRAG
from app.storage.qdrant import QdrantStore
from app.storage.vector import Embedder, Retriever, VectorStore, load_ranker
from evals.report import report
from evals.scoring import score

HERE = Path(__file__).parent
USER, DOC = "eval", "policy"


def windows(text, size, overlap):
    # Labels are evaluation-only. Include continued sections even without their heading.
    words, labels = [], []
    section = ""
    for line in text.splitlines():
        header = re.match(r"^## .*?\(([A-Z]+-\d+)\)", line)
        if header:
            section = header.group(1)
        row = line.split()
        words.extend(row)
        labels.extend([section] * len(row))
    for start in range(0, len(words), size - overlap):
        ids = sorted(set(labels[start:start + size]) - {""})
        yield TextChunk(" ".join(words[start:start + size]), start // (size - overlap),
                        section_id=" ".join(ids))
        if start + size >= len(words):
            break


def found(chunks):
    return {section for chunk in chunks if chunk['metadata'].get('document_id') == DOC
            for section in chunk['metadata']['section_id'].split()}


def benchmark(cases, searches):
    for name, search in searches.items():
        for case in cases:
            start = time.perf_counter()
            chunks = search(case["question"], 5)
            ms = (time.perf_counter() - start) * 1000
            gold = set(case["sections"].split())
            ids = found(chunks)
            yield dict(mode=name, id=case["id"], ms=round(ms, 3),
                       hit1=int(bool(found(chunks[:1]) & gold)) if gold else '',
                       hit5=int(bool(ids & gold)) if gold else '',
                       coverage=len(ids & gold) / len(gold) if gold else '',
                       retrieved=" ".join(
                           ("" if c['metadata']['document_id'] == DOC else c['metadata']['document_id'] + ":")
                           + (c['metadata']['section_id'] or str(c['metadata']['chunk_index'])) for c in chunks))


def answers(cases, retriever, model, nli, think=False, ollama_url="http://127.0.0.1:11434",
            timeout=180.0):
    client = OllamaClient(ollama_url, model, model, think, timeout)
    for case in cases:
        times, verdict_times = {}, []

        def event(e):
            elapsed = time.perf_counter() - start
            times.setdefault(e["event"], round(elapsed, 4))
            if e['event'] == 'critic_verdict':
                verdict_times.append(elapsed)

        rag = CriticRAG(retriever, client, nli, max_attempts=3, progress_callback=event)
        start = time.perf_counter()
        try:
            state = rag.run(case["question"])
        except RuntimeError as exc:
            print("error", case["id"], str(exc), flush=True)
            for mode in ('no-critic', 'critic-1', 'critic-3', 'full'):
                yield dict(mode=mode, id=case["id"], model=model, seconds='', calls='',
                           extractive='', first_token='', answer='', retrieved='', correct=0,
                           refused='', deferred_correctly=0 if case["defer"] == "1" else '', citation='', faithfulness='',
                           error=1, error_message=str(exc)[:300], trace='')
            continue
        elapsed = time.perf_counter() - start
        trace = state['trace']
        # Each ablation is an exact prefix: before the first LLM acceptance, NLI never runs.
        first = trace[0]
        refused = first['answer'].strip().upper().startswith('INSUFFICIENT')
        variants = [('no-critic', first, refused, times['generate_complete'], int(not first['extractive']))]

        def calls(n):
            return 3 * n - 1 - sum(t['extractive'] for t in trace[:n])

        for cap in (1, 3):
            last = next((t for t in trace[:cap] if t['llm_supported']), trace[:cap][-1])
            n = last['attempt']
            variants.append((f'critic-{cap}', last, not last['llm_supported'], verdict_times[n-1], calls(n)))
        variants.append(('full', trace[-1], state['refusal'], elapsed, calls(len(trace))))
        measured = {}
        for mode, attempt, refused, seconds, count in variants:
            answer = REFUSAL if refused else attempt['answer']
            chunks = attempt['chunks']
            key = (attempt['attempt'], refused)
            if key not in measured:
                # The full pipeline already measured this exact draft against
                # its citations. Reuse that score outside the timed section.
                support = attempt["grounding_score"] if attempt["llm_supported"] else None
                measured[key] = score(case, answer, chunks, refused, nli, cited_support=support)
            print(mode, case["id"], round(seconds, 2), answer[:100], flush=True)
            yield dict(mode=mode, id=case["id"], model=model, seconds=round(seconds, 4),
                       calls=count, extractive=int(attempt["extractive"]), first_token=times.get('draft_token', ''), answer=answer,
                       retrieved=' '.join(c['metadata']['section_id'] or '-' for c in chunks),
                       **measured[key], error=0, error_message='',
                       trace=json.dumps([{k: v for k, v in entry.items() if k != "chunks"}
                                         for entry in trace], ensure_ascii=False) if mode == 'full' else '')


def write(path, rows):
    with path.open('w', encoding='utf8', newline='') as stream:
        for i, row_data in enumerate(rows):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row_data, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row_data)
            stream.flush()
    report(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', choices=['retrieval', 'answers'])
    parser.add_argument('--ids', type=int, nargs='+')
    parser.add_argument('--model', default='llama3.2:3b')
    parser.add_argument('--think', action='store_true', help='Enable model reasoning while streaming only its final answer.')
    parser.add_argument('--ollama-url', default=os.getenv('EVAL_OLLAMA_URL', 'http://127.0.0.1:11434'))
    parser.add_argument('--timeout', type=float, default=180.0, help='Ollama request timeout in seconds.')
    parser.add_argument('--url', default=os.getenv('EVAL_QDRANT_URL'))
    parser.add_argument('--out', type=Path, default=Path('data/eval'))
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    args.out.mkdir(exist_ok=True, parents=True)
    with (HERE / 'questions.csv').open(encoding='utf8') as f:
        cases = [c for c in csv.DictReader(f) if not args.ids or int(c['id']) in args.ids]
    if not cases:
        parser.error('no matching cases')
    settings = Settings(_env_file=None)
    text = load_document((HERE / 'policy.md').read_bytes(), 'policy.md').text
    chunks = recursive_chunks(text)
    embedder = Embedder(settings.embedding_model)
    nli = NLIValidator(settings.nli_model)
    with tempfile.TemporaryDirectory() as temp:
        def chroma(name, parts):
            store = VectorStore(Path(temp) / name, embedder)
            store.add(parts, DOC, "policy.md", USER)
            return Retriever(store, USER, [DOC])

        q = QdrantStore(args.url, embedder, 'eval_' + uuid4().hex)
        try:
            q.add(chunks, DOC, 'policy.md', USER)
            ranker = load_ranker(settings.reranker_model)
            full = Retriever(q, USER, [DOC], ranker)
            if args.only in (None, 'retrieval'):
                dense = chroma('chroma', chunks)
                # Measure each store with the same warm query embeddings.
                for case in cases:
                    embedder.query(case['question'])
                searches = {
                    'original': chroma('original', list(windows(text, 500, 50))).search,
                    'window120': chroma('small', list(windows(text, 120, 12))).search,
                    'chroma': dense.search,
                    'qdrant-dense': lambda s, k: q.search(s, k, USER, [DOC], hybrid=False),
                    'hybrid': Retriever(q, USER, [DOC]).search,
                    'reranked': Retriever(dense.index, USER, [DOC], ranker).search,
                    'full': full.search,
                }
                write(args.out / 'retrieval.csv', benchmark(cases, searches))
            if args.only in (None, 'answers'):
                write(args.out / 'answers.csv', answers(cases, full, args.model, nli, args.think,
                                                        args.ollama_url, args.timeout))
        finally:
            q.client.delete_collection(q.name)
            q.client.close()


if __name__ == '__main__':
    main()
