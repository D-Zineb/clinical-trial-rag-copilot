# Graph-value findings — November 16, 2026

**Structured relation retrieval helps on these source-defined questions. This
experiment does not demonstrate a unique graph advantage or clinical eligibility
matching.** The default production append-only hybrid was not replaced.

## Experiment

32 source-derived development queries: eight each for gene, drug+gene,
condition+gene and condition+drug+gene. Labels enumerate trial-arm, intervention,
condition and pharmacology target records from the saved 769-trial snapshot.
They describe explicit source predicates, not efficacy, patient mutation
eligibility, resistance or independently reviewed clinical relevance.

All arms use the same stored BGE-small chunk embeddings and max-cosine trial
scores, rank unique trials and cap final candidate lists at 100. Structured arms
can inspect all source relationships before selecting those candidates. Flat
joins use the same facts as graph traversal. No LLM is used and no cloud data
was modified. Detailed source/vector/code hashes are in the run manifest.

The [protocol](graph_value_protocol.md) records the exploratory amendment adding
the flat-extracted parity control. The second run reused the exact original
[frozen cases](cases/graph_value_source_v1.jsonl), with no label or retrieval
changes. These are development controls, not a held-out clinical benchmark.

## Results

| Experimental ranking | nDCG@10 | Source-match recall@100 |
| --- | ---: | ---: |
| Dense | 0.386 | 0.641 |
| Append-only fusion policy diagnostic | 0.386 | 0.641 |
| Neo4j predicates, production entity extraction | 0.477 | 0.500 |
| Flat predicates, identical entity extraction | 0.500 | 0.500 |
| Neo4j predicates, correct entities supplied | 0.969 | 1.000 |
| Flat predicates, correct entities supplied | 1.000 | 1.000 |

These graph-assisted scores use constraint-aware candidate selection followed
by the shared dense ranking. They are not scores for the unchanged production
append-only fusion path. The append-only diagnostic isolates its ordering policy
at a full unique-trial budget; it does not invoke production mixed-chunk retrieval
or sibling expansion.

The graph oracle improves nDCG@10 over dense by 0.583, but is 0.031 below the flat
oracle. Flat predicates are an exact structured implementation of the reference
semantics, so their perfect score establishes a contract control, not a clinical
accuracy result. This experiment demonstrates a benefit from structured source
relations on questions designed to ask for those relations. It cannot establish
that Neo4j is necessary, that graph storage improves quality over flat joins, or
that these questions represent real patient needs.

The graph/flat gap includes identity-contract differences: our source reference
uses exact case-insensitive drug names with type-prefix removal, whereas
production ingestion additionally normalizes dose, salts, formulations and comma
suffixes. Examples include `80mg Osimertinib`, `Erlotinib Hydrochloride` and
`Afatinib, Osimertinib, Carboplatin and Pemetrexed`. These differences were not
relabelled after seeing results and are not automatically incorrect clinical
links. An adjudicated identity map is needed for a stronger comparison.

## Bottlenecks

- All 16 condition-based cases return no graph/flat matches with current query
  extraction. Nested vocabulary matches become extra conjunctive conditions.
  For example, `Non-Small Cell Lung Cancer` also extracts `Small Cell Lung Cancer`,
  `Lung Cancer` and `Cancer`. Source query-interpretation traces record this bug.
- With a synthetic age-62/ECOG-1 profile, the conservative whole-section parser
  assesses **0 of 1,517 real source sections** and produces **0 complete trial
  eligibility assessments**. This measures coverage, not clinical correctness.
- Extra-work p50 in the paired run was about 77 ms for graph oracle queries and
  2 ms for local flat predicates. These exclude shared dense scoring and compare
  local work with network calls; they are not production latency benchmarks.

## Decision

Do not claim a demonstrated graph-specific or clinical benefit. Keep dense search
as the current ranking baseline. If retaining Neo4j, describe its role as a
structured relation and provenance store, with a measured relation-query benefit
against dense search on this limited experiment.

Before claiming patient-matching value: repair overlapping entity extraction,
review identity mappings, represent atomic eligibility logic and treatment/variant
scope, then evaluate independently reviewed, held-out patient profiles against
both dense and equally structured flat baselines. Do not tune and report these
same 32 development questions as independent validation.

## Reproduce and inspect

```bash
uv run python -m clinical_trial_rag_copilot.eval.graph_value \
  --snapshot eval/pipeline_runs/20261116T070337Z \
  --cases eval/cases/graph_value_source_v1.jsonl
```

- Initial run: `eval/graph_value_runs/20261116T092051Z/`
- Paired run: `eval/graph_value_runs/20261116T092534Z/`
- Both contain frozen cases, source/vector manifest, measurements and report.
  The paired run also contains query-interpretation traces.
- Offline regression suite: **80 tests pass**.
