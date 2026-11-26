# Retrieval corrections and validation

These changes fix query interpretation and ranking. They do not establish clinical
eligibility accuracy or a graph-specific advantage over equally structured joins.
The original 32 source-derived cases remain development data.

## Retrieval contract

- Longest non-overlapping entity mentions win. Cross-type ties prefer drug/gene
  vocabularies over registry condition tags. NSCLC/SCLC have explicit aliases.
- Categories are conjoined. Within each category the default is ALL; a simple
  explicit `A or B` uses ANY. Mixed Boolean scope, cross-category OR, negation,
  and patient mutation/eligibility language trigger a visible dense-only fallback.
  This deterministic extractor is deliberately not a general clinical parser.
- A gene constraint means a source target relation on an administered requested
  drug. It does not mean an eligible patient mutation or an inhibitory effect.
- Trial safety predicates and paper condition predicates are unsupported; those
  graph branches do not silently ignore the constraint.
- Production enumerates graph matches before scoring. A configurable dense chunk
  candidate budget defaults to max(100, 4 * final_k). Trial IDs are deduplicated.
- Stored vectors score graph candidates with max chunk cosine. Supported graph
  matches rank before other scored candidates, then cosine breaks ties. Dense
  candidates remain available when graph coverage is incomplete. Missing graph
  vectors are reported and rank after scored candidates. This is a development
  constraint-ranking policy, not a trained or clinically validated reranker.
- The final graph evidence is limited to selected documents. Graph-only winners
  receive source chunks for synthesis. Trials also retain sibling expansion.
- Exact scoring can require many Pinecone fetches. Enumeration is appropriate for
  this snapshot; production scaling needs latency/cost measurements and an
  explicitly evaluated candidate cap, not silent ID-based truncation.

## Graph ingestion and rollout

New graphs use `HAS_TARGET` with action type, `MENTIONS_DRUG`, `MENTIONS_GENE`,
and `INDEXED_ADVERSE_EVENT`. Edges record source dataset/PMID and evidence kind.
Drug identity removes only the Drug:/Biological: prefix and normalizes case;
combinations, salts, formulations and dosage remain distinct. Only typed Drug or
Biological arm interventions create drug links. Equivalent identities require a
reviewed, versioned alias map; no such map is fabricated here.

The retriever reads both legacy and new relation names. Existing legacy links are
interpreted only as discovery evidence. No cloud graph was rebuilt by this change.
Trial ingestion refuses legacy identity graphs to prevent stale links surviving
alongside corrected ones. Build a fresh database from the frozen source files,
run graph/source parity checks, then switch the application connection. Preserve
the old database for rollback. Do not delete the current graph to deploy this patch.
Re-ingestion into a populated v2 database is not a source-deletion synchronizer;
use a fresh database for changed snapshots as well.

## Eligibility scope

Criteria v2 splits only flat bullet lists without introductions, nested bullets,
OR, or exception logic. Each item retains exact source offsets, source hash, and
its complete parent section. Simple numeric age/ECOG clauses can be assessed;
compound, temporal, treatment and variant clauses remain unknown. Whole-trial
eligibility verdicts remain disabled until reviewed extraction and clinical
validation exist. This is an incremental coverage fix, not a complete clinical
matching engine.

## Evaluation

1. Run `uv run pytest -q` for offline regression checks.
2. Run `uv run python -m clinical_trial_rag_copilot.eval.graph_evaluation --cases
   eval/pipeline_runs/20261116T070337Z/graph_cases.jsonl --limit 10000` for read-only
   graph-query diagnostics. Explicit diagnostic limits still affect recall;
   production retrieval requests all graph matches. Reference and production
   now share the declared ALL/ANY semantics but use separate query implementations.
3. Run `uv run python -m clinical_trial_rag_copilot.eval.graph_value --snapshot
   eval/pipeline_runs/20261116T070337Z --cases eval/cases/graph_value_source_v1.jsonl`.
   This preserves old source labels, flat controls, and append-only diagnostic,
   and adds a replay of the actual production fusion against saved vectors. The
   replay uses a mixed trial/paper chunk candidate pool and sibling expansion;
   it is not a Pinecone latency benchmark. Dense-only ablation scores all trials.
4. Prepare independent held-out questions with topic IDs, graded relevance
   judgments and reviewer approval. Pool BM25, dense, lexical+dense, graph and
   equivalent flat-structured rankings for review. Label evidence paths and
   constraint violations separately. Freeze corpus/index/model hashes, final
   document/context budgets and cost measurements. Keep topic families separate
   across development/test; do not promote these 32 cases to held-out validation.
5. Use `uv run python -m clinical_trial_rag_copilot.eval.judged_retrieval --input
   reviewed_rankings.json --output evaluated_rankings.json` for graded evaluation.
   The module docstring specifies the input format. It rejects draft labels and
   declared development/test topic overlap. It reports graded nDCG, fixed-k
   precision, judged coverage, per-category scores, and paired topic bootstrap
   intervals. Unjudged top-k documents invalidate nDCG/precision for that query;
   recall is reported only when authors declare judgments exhaustive. Review
   status and exhaustiveness still require honest human annotation.

No-answer cases should have all-zero reviewed judgments and be assessed for
correct abstention separately; nDCG is undefined when no relevant item exists.
Answer faithfulness and citation support are a separate evaluation after retrieval.
