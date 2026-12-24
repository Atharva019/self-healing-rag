# Deployment

The authenticated local demo uses FastAPI, SQLite, Qdrant, local Ollama, MiniLM embeddings, and a CPU cross-encoder and NLI model. Follow the [README](README.md) to create a private API key and run the documented Compose stack. The app listens on loopback port 18000 and Qdrant listens on loopback port 16334. The Docker volumes keep the index, SQLite records, and model weights between runs.

The [demo walkthrough](demo/walkthrough.webm) records the upload, streamed draft, final verdict, citation, and repeated-query interaction against the fictional Nexora policy. The [evaluation guide](evals/README.md) has the commands for the isolated test index and live API smoke checks.

## Model endpoint

The Compose stack reads `OLLAMA_BASE_URL`, `GENERATOR_MODEL`, and `CRITIC_MODEL` from the environment. By default, it connects to the existing Ollama server at `http://127.0.0.1:11434`. The benchmark also accepts `--ollama-url` or `EVAL_OLLAMA_URL`, so a separate user-owned test server can use a different loopback port.

## Hosted demo

For an internet-facing deployment, use an authenticated TLS reverse proxy, a private Qdrant service, a persistent data volume for SQLite, a host sized to run the embedding and NLI models, and a reachable inference provider. The application currently assumes a single worker for its in-process rate limiter and cache. Test the hosted environment with the synthetic fixture before admitting other documents.

A public hosted deployment needs a hosting account and resources for both model inference and persistent storage. The current Render CLI has no authenticated account, and no external service has been created. The local Compose stack can be used for an interview demo immediately after starting its configured Ollama server.
