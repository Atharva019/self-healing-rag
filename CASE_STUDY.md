# When a correct draft becomes a refusal

A customer asks for the pre-tax Starter price. The source says ₹499. The generator returns ₹499 and the critic accepts it. The original API still refuses. This happened because the workflow checked whether the attempt budget had expired before checking acceptance. Every answer on the last attempt was discarded.

I reproduced that failure on the original branch, added a regression test and reversed the decision order. That fixed a software defect. A separate experiment was needed to find out whether the critic itself helped.

## What changed

```mermaid
flowchart TD
    U[Authenticated upload] --> P[Pages, headings and complete tables]
    P --> D[Dense embeddings and BM25]
    D --> I[(Qdrant or dense Chroma)]
    D --> M[(SQLite ownership and commit)]
    Q[Authenticated question] --> F[Owner and document filter]
    M --> F
    F --> I
    I --> R[Up to 20 candidates]
    R --> K[Cross-encoder top five]
    K --> A[Stream an unverified draft]
    A --> V{Critic and cited evidence}
    V -->|Supported| Y[Return answer and trace]
    V -->|Rejected| B{Attempts left?}
    B -->|Yes| X[Reformulate with failure reason]
    X --> F
    B -->|No| N[Refuse]
```

The first attempt now uses the two strongest reranked sources. On retry, the workflow can propose a short source excerpt or ask the generator to try again with more context. The search query can change while generation and verification continue to answer the original question. A missing reference, an unsupported statement and a missing fact produce different retry feedback.

An API key selects a workspace. A user cannot supply a different owner in a query. A vector write failure rolls back SQLite and triggers a scoped cleanup. Even if cleanup fails, queries can only search document IDs committed for that owner. Tests force the failure after vector insertion and attempt cross-user reads and deletes on both stores.

## Experiment

The [corpus](evals/policy.md) is fictional Nexora support policy NC-CS-001 v2.1. The [70 development cases](evals/questions.csv) cover direct lookups, refunds, service levels, version conflicts, unsupported requests and adversarial inputs. Only the policy was indexed. The local generator and critic both used Ollama `llama3.2:3b` on a GTX 1650. MiniLM embeddings, the MS MARCO MiniLM cross-encoder and DeBERTa NLI ran on CPU.

The [master sample](evals/results/master-sample.csv) had ten queries with a one-attempt limit. All ten were refused, including three with an acceptance verdict. Mean time to the original final response was 32.14 seconds. This was a diagnostic sample. The comparison below holds the upgraded retriever fixed to separate critique from retrieval changes.

### Retrieval

A correct source ranked first on 37 of 68 labeled questions with the original four windows, 51 with structured dense retrieval, 61 with Qdrant hybrid retrieval and 63 with reranking. The original top-five result always included the entire corpus. The final pipeline retrieved a labeled section within five on 66 of 68 questions. Q65 asked about unsupported Okta integration and Q70 requested another customer’s ticket data. Neither expected section was found.

The [timing table](README.md#retrieval-benchmark) shows that reranking cost more than a second on this CPU for just two extra first-place hits over hybrid retrieval. Chroma and Qdrant returned identical reranked hit rates because all 13 structured chunks fit into the candidate pool.

A second experiment expanded the index to 117 structured chunks by introducing eight similar fictional policy documents and prefixing the original questions with the target company. The correct company and section were required for a hit. Original windows achieved 95.6% top-five hits and the hybrid reranked pipeline achieved 98.5%. Structured dense search reached 94.1%, compared with 97.1% for hybrid search alone. The experiment exposes source selection under competition from similar documents. See the [stress-test CSV](evals/results/stress-retrieval.csv).

### Answer quality

See the [scoring method](evals/README.md#how-the-metrics-work). Each mode stops at a different point in the same measured trace. The CSVs retain the actual model text and source IDs. First-token times describe provisional drafts. Full-mode refusals count against correctness on answerable questions. Citation and entailment averages exclude refused answers and questions without a supporting source.

The complete intermediate 70-question run with Llama 3.2 3B recorded 38 correct first drafts and 30 correct final answers. Full validation reached 94.6% average entailment over returned, scored answers, up from 81.4% for drafts, and increased latency from 2.11 to 13.03 seconds. The full pipeline refused 35 of 70 cases. Citation support reached 100% on scored returned answers. Both metrics benefit from the stricter filter and the same NLI model used for acceptance. The independent correctness and coverage measures exposed the cost.

On the ten matched original questions, the legacy response appeared after 32.14 seconds on average. The new streaming pipeline produced a first draft after 1.94 seconds and the full result after 14.05 seconds. The first version buffered the response, so the comparison measures the time until content becomes visible.

The next numeric replay changed the exact 99.0% availability answer from 25% to 10%, and recovered the 10%, 25%, and 50% bands. The four successful cases were all availability questions. The refund and approval questions still exposed incomplete answers and false refusals. The false calculation in the annual refund case prompted an additional arithmetic check in both the workflow and evaluator.

See [independent results files](evals/results/) and the [local browser walkthrough](demo/walkthrough.webm). The walkthrough uses an authenticated synthetic workspace and shows the draft, verification verdict, source and cache behavior.

## What failed

- Splitting tables into whitespace windows made rows hard to distinguish. The original model assigned Enterprise’s response time to Pro. Keeping complete rows and pairing cell values with headers produced the correct one-business-hour Pro P1 target.
- The old NLI initialization passed a duplicate option to the model library and fell back to word overlap. Treating paragraphs as single premises also yielded weak scores on direct quotes. The revised validator loads cached weights explicitly and checks individual sentences and rows. The benchmark fails if NLI is unavailable.
- The critic sometimes rejected sound paraphrases. Returning to the actual text recovered a correct legal-hold answer after the model initially described the normal deletion schedule. In other cases a valid answer still became a refusal.
- NLI alone did not resolve numeric boundaries. At exactly 99.0% availability the first run accepted a 25% credit with an entailment score of 0.7943. The correct band gives 10%. A subsequent change compares numbers with explicit bounds in the retrieved text and rejects a percentage from a neighboring clause. It skips ambiguous matches. Unit tests change the values, units and inequalities independently of the policy fixture.

## Next experiment

Freeze these prompts and evaluate on a second policy with different limits, more than 20 chunks, conflicting versions and new tenants. Have reviewers score the final answers and citations independently. Compare a stronger critic with the local model on identical drafts, especially cases where the first answer was correct and the final result was a refusal. Measure how often the checker prevents an error and how often it withholds the right answer.
