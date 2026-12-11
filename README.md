<div align="center">

# Production RAG

### Hybrid Retrieval-Augmented Generation System

[![Python](https://img.shields.io/badge/Python-3.12%2B-088484?style=plastic&logo=python&logoColor=white)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-1.0.0-088484?style=plastic)](pyproject.toml)
[![Tests](https://img.shields.io/badge/repository_report-154%20passing-088484?style=plastic)](tests/)
[![Retrieval](https://img.shields.io/badge/retrieval-Hybrid%20%2B%20Reranking-088484?style=plastic)](app/retrieval/)
[![Storage](https://img.shields.io/badge/storage-pgvector%20%2B%20BM25-088484?style=plastic)](app/storage/)
[![License](https://img.shields.io/badge/License-MIT-088484?style=plastic)](LICENSE)

**RAG Infrastructure · Hybrid Search · Grounded Generation · Evaluation Engineering**

A modular RAG backend that combines dense vector retrieval, BM25 lexical search, hybrid ranking, optional reranking, citation validation, and reproducible evaluation.

</div>

> **Portfolio context:** Production RAG demonstrates retrieval infrastructure and engineering controls. Its published quality and latency figures come from a deterministic mock pipeline with an in-memory store; they are not real-provider or production measurements.

---

## Table of Contents

<details>
<summary>Show more...</summary>

- [Problem](#1-problem)
- [Architecture](#2-architecture)
    - [Pipeline components](#pipeline-components)
- [Technology Decisions](#3-technology-decisions)
- [Implementation](#4-implementation)
    - [Prerequisites](#prerequisites)
    - [Install](#install)
    - [Run offline (default mock providers)](#run-offline-default-mock-providers)
    - [Switch to real providers](#switch-to-real-providers)
    - [API surface](#api-surface)
- [Evaluation](#5-evaluation)
    - [Built-in offline evaluation](#built-in-offline-evaluation)
    - [Reproduce](#reproduce)
- [Performance](#6-performance)
    - [Mock benchmark latency](#mock-benchmark-latency)
    - [Cost tracking](#cost-tracking)
- [Deployment](#7-deployment)
    - [Docker Compose](#docker-compose)
    - [Local OpenAI-compatible provider](#local-openai-compatible-provider)
- [Limitations](#8-limitations)
- [Documentation](#documentation)
- [Author](#author)

</details>

---

## 1. Problem

A basic RAG demo often connects an embedding model to a vector database and passes retrieved chunks to an LLM. That is insufficient for a system that needs predictable ingestion, retrieval traceability, bounded context, structured failures, citation validation, cost visibility, and repeatable quality evaluation.

Production RAG addresses these concerns as a modular backend pipeline.

**Engineering objectives**

- Ingest and normalize documents with failure isolation.
- Combine semantic retrieval with lexical matching.
- Support ranking fusion and optional reranking.
- Assemble bounded context and generate source-grounded answers.
- Validate citations against retrieved evidence.
- Expose retrieval, answer, latency, and cost metrics.
- Keep local/offline development deterministic and avoid silent fallback from a configured production database.

## 2. Architecture

```text
                  FastAPI
                     ↓
               RAG Orchestrator
                     ↓
       ┌─────────────┴─────────────┐
       ↓                           ↓
  Dense Retrieval             Lexical Retrieval
  PostgreSQL/pgvector         BM25 index
       └─────────────┬─────────────┘
                     ↓
              Hybrid Fusion
             (linear / RRF)
                     ↓
             Optional Reranking
                     ↓
              Context Builder
          (chunks / chars / tokens)
                     ↓
               LLM Provider
                     ↓
          Citation Validation
                     ↓
          Answer + Evaluation
          Metrics + Request Trace
```

### Pipeline components

| Component        | Responsibility                                                          |
| ---------------- | ----------------------------------------------------------------------- |
| API layer        | FastAPI routes and typed request/response models                        |
| Ingestion        | Document loading, validation, parsing, and chunk creation               |
| Chunking         | Fixed, recursive, and sentence-oriented strategies                      |
| Embeddings       | Mock and OpenAI-compatible embedding providers                          |
| Vector storage   | In-memory development store and PostgreSQL/pgvector store               |
| Lexical index    | BM25 retrieval over indexed chunks                                      |
| Hybrid retrieval | Linear score fusion and Reciprocal Rank Fusion (RRF)                    |
| Reranking        | Optional mock or cross-encoder reranker                                 |
| Context builder  | Deterministic selection with chunk, character, and token budgets        |
| Generation       | Provider abstraction, grounded prompt construction, citation validation |
| Evaluation       | Retrieval and answer metrics over annotated cases                       |
| Observability    | Structured logs, request IDs, in-process metrics, and trace data        |

## 3. Technology Decisions

| Decision                       | Rationale                                                                            |
| ------------------------------ | ------------------------------------------------------------------------------------ |
| Python 3.12+                   | Modern typed backend and async ecosystem                                             |
| FastAPI + Pydantic             | Typed HTTP API and validation boundary                                               |
| PostgreSQL + pgvector          | Persistent vector storage and similarity search for the configured database path     |
| BM25 lexical index             | Complement dense retrieval for exact terms and lexical relevance                     |
| Linear fusion + RRF            | Make hybrid ranking strategy configurable and comparable                             |
| Provider `Protocol` interfaces | Decouple pipeline orchestration from LLM and embedding vendors                       |
| Deterministic mock providers   | Offline tests and reproducible benchmark runs without API credentials                |
| Structured error taxonomy      | Stable machine-readable failure handling across ingestion, retrieval, and generation |
| LRU caching                    | Avoid repeated embedding, retrieval, and reranking work for stable inputs            |
| Docker Compose                 | Repeatable local service setup with PostgreSQL and pgvector                          |

## 4. Implementation

### Prerequisites

- Python 3.12+
- Docker / Docker Compose for the PostgreSQL deployment path
- Optional: PostgreSQL 16+ with pgvector
- Optional: OpenAI API credentials for real LLM and embedding calls

### Install

From the repository root:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
cp .env.example .env
```

### Run offline (default mock providers)

```bash
uvicorn app.main:app --reload
```

Open `http://localhost:8000/docs` for the interactive API documentation.

Ingest a text document:

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"text":"Hybrid search combines dense and lexical retrieval."}'
```

Run a grounded query:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is hybrid search?","top_k":5,"rerank":true}'
```

### Switch to real providers

Set the provider and credentials in `.env`:

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=<model-id>
LLM_API_KEY=<llm-api-key>
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=<embedding-model-id>
EMBEDDING_API_KEY=<embedding-api-key>
```

Use the model and embedding dimensions supported by the selected provider and the configured pgvector schema. Never commit secrets.

### API surface

| Method | Endpoint            | Purpose                                               |
| ------ | ------------------- | ----------------------------------------------------- |
| GET    | `/health`           | Health and provider/storage status                    |
| POST   | `/documents`        | Ingest one text document                              |
| POST   | `/documents/batch`  | Batch ingestion with per-document failure isolation   |
| POST   | `/documents/upload` | Multipart file upload                                 |
| POST   | `/documents/bytes`  | Base64 document ingestion                             |
| GET    | `/documents/{id}`   | Document metadata and chunk count                     |
| POST   | `/search`           | Retrieval without generation                          |
| POST   | `/query`            | End-to-end RAG query                                  |
| POST   | `/evaluate`         | Evaluate supplied cases                               |
| GET    | `/metrics`          | Runtime counters, gauges, histograms, and cache stats |

See `app/api/routes.py` for the definitive API contract.

## 5. Evaluation

### Built-in offline evaluation

The repository includes a deterministic fixture with **18 documents and 51 queries**. The benchmark uses mock embeddings, a mock LLM, an in-memory vector store, `top_k=5`, and one repeat.

Reported retrieval metrics from `EVALUATION.md`:

| Metric      | Result |
| ----------- | -----: |
| Hit Rate@5  | 0.9608 |
| MRR         | 0.8415 |
| NDCG@5      | 0.5354 |
| Recall@5    | 0.4804 |
| Precision@5 | 0.1961 |

Reported answer-side metrics:

| Metric                           | Result |
| -------------------------------- | -----: |
| Answer relevance (lexical proxy) | 1.0000 |
| Answer keyword overlap           | 0.9346 |
| Evidence sufficient              | 1.0000 |
| Citation correctness             | 0.3202 |
| Groundedness                     | 0.3202 |

The mock generator cites the top three retrieved chunks, whether or not each chunk contributed to the answer. This behavior explains the low citation correctness / groundedness values and is documented rather than hidden. Answer metrics are deterministic proxies, not LLM-as-judge scores.

### Reproduce

```bash
pytest -m benchmark -v
```

The run writes:

- `benchmarks/last_benchmark.json` — latency, token, and cost data.
- `benchmarks/last_evaluation.json` — retrieval and answer metrics.

The repository README reports **154 passing tests**, with integration tests requiring external PostgreSQL / real-provider configuration. This count and the static-analysis status are repository-reported; they were not rerun as part of preparing this README.

## 6. Performance

### Mock benchmark latency

The supplied benchmark artifact reports the following values for 51 queries, 18 documents, a mock pipeline, and a single repeat:

| Stage      |  Mean |   p50 |   p95 |
| ---------- | ----: | ----: | ----: |
| Retrieval  | <1 ms | <1 ms | <2 ms |
| Reranking  | <1 ms | <1 ms | <1 ms |
| Generation | <1 ms | <1 ms | <1 ms |
| End-to-end | <2 ms | <2 ms | <3 ms |

These values characterize the deterministic mock/in-memory path only. They do not predict latency with networked PostgreSQL, real embedding models, real rerankers, or hosted LLMs. The single-repeat fixture is also not a load or capacity test.

### Cost tracking

The mock provider has no real price, so the benchmark correctly reports `pricing_known=false` and does not fabricate a cost. Real-provider cost measurements require provider token usage and a current pricing configuration.

## 7. Deployment

### Docker Compose

The repository includes a multi-stage `Dockerfile` and `docker-compose.yml` for the API and PostgreSQL/pgvector service.

```bash
cp .env.example .env
# Configure DATABASE_URL and real provider credentials if required.
docker compose up -d
curl http://localhost:8000/health
```

The configured PostgreSQL path must be reachable. The application is designed to raise a structured storage error rather than silently replacing an unavailable production database with an in-memory store.

### Local OpenAI-compatible provider

When the API runs in Docker and a compatible model server runs on the host, configure the host-reachable endpoint, for example:

```dotenv
LLM_BASE_URL=http://host.docker.internal:1234/v1
```

Validate connectivity from inside the container and verify provider compatibility before relying on the deployment.

## 8. Limitations

- **Mock evaluation only:** the published 18-document / 51-query benchmark uses mock embeddings, a mock LLM, and in-memory storage.
- **No real-provider quality claim:** real LLM answer quality, embedding retrieval quality, and citation behavior have not been established by the published mock run.
- **Citation metric caveat:** the mock generator cites the top three chunks; citation correctness and groundedness are 0.3202 in the fixture.
- **Proxy answer metrics:** answer relevance and keyword overlap are deterministic lexical proxies, not human evaluation or LLM-as-judge results.
- **No production load test:** the single-repeat benchmark does not establish throughput, concurrency capacity, or service-level objectives.
- **Integration dependencies:** PostgreSQL and real-provider integration tests require external services and credentials.
- **Deployment status:** Docker deployment configuration is present, but this README does not claim a publicly hosted production service.
- **Roadmap items remain:** larger annotated datasets, real-provider benchmark publication, external reranker integrations, streaming, multi-tenant access control, and OTLP export are listed as future work in the repository documentation.

## Documentation

- [Architecture](ARCHITECTURE.md)
- [Evaluation methodology](EVALUATION.md)
- [Benchmark methodology](BENCHMARKS.md)
- [Implementation plan](IMPLEMENTATION_PLAN.md)
- [Environment configuration](.env.example)

## Author

**Alex Nechyporenko - AI Systems Engineer**

[![GitHub](https://img.shields.io/badge/GitHub-informational?style=plastic&logo=refinedgithub&logoColor=white&color=088484)](https://github.com/alexnechyporenko) [![LinkedIn](https://img.shields.io/badge/LinkedIn-informational?style=plastic&logo=linkedin&color=088484)](https://www.linkedin.com/in/alexnechyporenko) [![site](https://img.shields.io/badge/Portfolio-00C7B7?style=plastic&logo=netlify&color=088484&logoColor=white)](https://alexnechyporenko.dev)

---

<div align="center">

**RAG Infrastructure · Hybrid Retrieval · Evaluation Engineering**

[![License](https://img.shields.io/badge/License-MIT-088484?style=plastic)](LICENSE)

</div>

---
