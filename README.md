# Oncology Clinical Trial GraphRAG Copilot

An AI assistant for exploring oncology clinical trials, scientific literature, and
pharmacology data, focused on **EGFR-related non-small-cell lung cancer**. It combines
semantic search with structured graph queries to generate answers with source citations.

**Status:** actively in development on AWS EC2, with Amazon S3 support for source data
storage. The application has not yet been deployed for end users.

## Features

- **Data pipeline:** collect and prepare data from ClinicalTrials.gov, PubMed, and MyChem.
- **Hybrid retrieval:** combine Pinecone semantic search with Neo4j relationships between trials, treatment arms, drugs, and genes.
- **Exact trial lookup:** prioritize source records when a question includes an NCT identifier.
- **Sourced answers:** assemble evidence for the LLM and check selected trial identifiers and drug–gene relationships against the graph.
- **API and interface:** FastAPI endpoints and a Streamlit interface for exploring results.
- **Observability and evaluation:** local traces, optional LangSmith tracing, retrieval benchmarks, and Ragas answer evaluation.

## Architecture

```mermaid
flowchart TD
    subgraph Sources["1. Data acquisition"]
        CT["ClinicalTrials.gov"] --> DATA["Prepared source datasets"]
        PUB["PubMed"] --> DATA
        MC["MyChem pharmacology"] --> DATA
        DATA --> STORE["Amazon S3 or local storage"]
    end

    subgraph Indexing["2. Indexing"]
        STORE --> GRAPH[("Neo4j knowledge graph")]
        STORE --> EMB["Chunking and FastEmbed embeddings"]
        EMB --> VECTOR[("Pinecone vector index")]
    end

    subgraph Retrieval["3. Evidence retrieval"]
        QUERY["User question"] --> HYBRID["Semantic search and graph queries"]
        GRAPH --> HYBRID
        VECTOR --> HYBRID
        QUERY --> EXACT["Exact NCT source lookup"]
        STORE --> EXACT
        HYBRID --> CONTEXT["Evidence selection and context assembly"]
        EXACT --> CONTEXT
    end

    subgraph Answer["4. Answer generation"]
        CONTEXT --> LLM["LLM synthesis"]
        LLM --> CHECK["Graph consistency checks"]
        CHECK --> OUTPUT["Answer with citations and verification status"]
        OUTPUT --> APP["FastAPI and Streamlit"]
    end
```

**Stack:** Python · Neo4j / Cypher · Pinecone · FastEmbed · FastAPI · Streamlit · AWS EC2 / S3 · Pytest · Ragas · LangSmith

## Getting started

Install dependencies with Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra eval
```

Create a `.env` file in the repository root with your service configuration:

```dotenv
NEO4J_URI=neo4j+s://YOUR_INSTANCE
NEO4J_USERNAME=YOUR_USERNAME
NEO4J_PASSWORD=YOUR_PASSWORD
VECTOR_STORE_PROVIDER=pinecone
PINECONE_API_KEY=YOUR_API_KEY
PINECONE_INDEX_NAME=clinical-trial-copilot
PINECONE_NAMESPACE=oncology-bge-small-v1
EMBEDDING_PROVIDER=fastembed
OPENAI_API_KEY=YOUR_API_KEY

# Optional: source storage on S3 instead of local data/output
# RAG_DATA_S3_URI=s3://YOUR_BUCKET/datasets/oncology
# AWS_DEFAULT_REGION=eu-west-3
```

Use the same index, namespace, and embedding configuration for ingestion and serving.
S3 access requires the AWS CLI and credentials, such as an EC2 IAM role with access
to the selected prefix. Without an LLM API key, the application uses a local template fallback.

For initial data preparation, run the following commands. Acquisition writes source
files; the next two commands populate the configured graph and vector indexes.

```bash
uv run python -m clinical_trial_rag_copilot.data.run_acquisition
uv run python -m clinical_trial_rag_copilot.graph.ingest
uv run python -m clinical_trial_rag_copilot.retrieval.vector_store
```

The vector command creates a fresh Pinecone namespace, caches embeddings by model
configuration and exact text in `eval/embedding_cache.sqlite3`, and verifies every
uploaded record and parent link. It saves a corpus, manifest, and readiness report
under `eval/index_rebuild_runs/`. Existing namespaces and application settings are
preserved. After a successful report (`ready: true`), set `PINECONE_NAMESPACE` to
the reported namespace in the application's configuration and restart its process.
Keep the previous namespace for rollback. For a chunking-only change, run only
the vector command; acquisition and Neo4j ingestion are unnecessary.

To recheck a completed or interrupted run without uploading again:

```bash
uv run python -m clinical_trial_rag_copilot.retrieval.vector_store --verify-run eval/index_rebuild_runs/RUN_ID
```

Incomplete uploads fail verification rather than being marked ready. Run the
build command again to start a fresh namespace; cached embeddings are reused.
For the local backend, a separate store is written inside the run directory;
set `LOCAL_VECTOR_STORE_DIR` to the reported `local_store` path to use it.
Corpus-fitted TF-IDF embeddings are never cached
across builds. FastEmbed uses two threads by default (`FASTEMBED_THREADS`).

Launch the API and interface in separate terminals:

```bash
uv run uvicorn clinical_trial_rag_copilot.api.main:app --port 8000
uv run streamlit run src/clinical_trial_rag_copilot/app/ui.py
```

### Query understanding and context selection

The copilot uses its configured LLM for an initial query plan before retrieval.
The versioned Pydantic contract in `retrieval/query_plan.py` defines intent,
original entity mentions, canonical names, roles, polarity, constraints with
`filter` versus `investigate` purpose, preferred sections, and ambiguities.
The validated plan is included in API answers and retrieval traces for inspection.

Names are checked against the vocabulary loaded from Neo4j. Exact matches and
explicit condition aliases are accepted; a spelling correction needs a unique
close vocabulary match. Gene spelling changes are not automatically accepted.
Unknown mappings remain unresolved; ambiguous drug mappings request clarification
before search. The original query always remains the answer question. A second
vector query uses only validated name replacements, preserving numbers, negation,
and trial IDs. Free-form LLM rewrites are not trusted in this first version.

Context selection applies uniformly to all selected trials:

| Intent | Additional sections fetched |
| --- | --- |
| Trial discovery or overview | Overview |
| List inclusion / exclusion criteria | The specified section |
| Investigate a criterion | Inclusion and exclusion |
| Patient eligibility | Overview, inclusion, and exclusion |
| Literature | Literature evidence |

Every selected child still fetches its full parent, regardless of the section
preference. This replaces the first-three-trials dossier rule. Missing requested
sections are flagged. A maximum overall context budget remains future work.

Phase, recruitment status, demographics, and eligibility constraints are recorded
as source-review requirements, not silently applied as hard retrieval filters.
Patient mutations and prior treatments are not interpreted as drug-target links.
Unsupported or uncertain graph interpretations skip graph discovery. Invalid LLM
output or a failed request falls back to original-query retrieval and conservative
section routing. Without a cloud LLM, this fallback runs without an extra LLM call.
The fallback graph vocabulary, when used, is explicitly marked as incomplete.

Offline coverage includes misspellings, ambiguous names, unsupported constraints,
negation and ID preservation, clarification responses, failed LLM calls, and
parent expansion under the new routing policy. These checks do not establish
an improvement in retrieval quality; that still needs a comparative evaluation.

API documentation: `http://localhost:8000/docs` · Interface: `http://localhost:8501`

## Evaluation and ongoing work

Future feature ideas and proposed scope are tracked in the [project backlog](BACKLOG.md).

```bash
uv run --extra eval python -m pytest -q
```

The last documented validation on **November 16, 2026** passed **108 automated tests**.
A five-question Ragas pilot helped improve exact trial lookup and answer focus:
the requested trial appeared in the top three results in **5/5 cases**, up from **4/5**.
These are development results on a small sample, not clinical validation.

Current work focuses on entity extraction, broader independently reviewed evaluations,
and eligibility-criteria analysis. The experimental `/api/v1/match` endpoint returns
candidate trials and source eligibility sections; it does not determine complete
patient eligibility.

- [Architecture and development roadmap](docs/design/oncology-graphrag.md)
- [Criterion review: usage and current scope](docs/design/criterion-review-usage.md)
- [Retrieval evaluation](eval/README.md)
- [Ragas pilot results and limitations](eval/ragas_pilot_comparison.md)
