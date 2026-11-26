# Graph-value experiment protocol

Purpose: test whether explicit relations help retrieve source-matching trials,
then distinguish structured-data benefit from graph-specific benefit. This is a
development experiment, not a proof of clinical eligibility or efficacy.

Cases are generated from the immutable oncology trial and pharmacology snapshot,
selected by deterministic SHA-256 ordering, and written before embedding/query
execution. Labels enumerate raw source arm/drug/target/condition joins, never
Neo4j query results. A separate flat-record implementation checks the same
predicates. Only exact case-insensitive identities and Drug:/Biological:
prefix stripping are assumed; production-normalization disagreements are visible.

Four categories: gene, drug+gene, condition+gene, condition+drug+gene. Up to eight
cases per category, each with 2–80 source-matching trials. Gene queries mean
“pharmacology target record,” not inhibition or patient mutation eligibility.
These source-derived questions are relational discovery controls; they are not
independent patient relevance judgments.

Arms share max-cosine document scores from the verified ingestion snapshot:

- Dense: all trial candidates ranked by semantic similarity.
- Flat oracle: exact structured source predicates with supplied correct entities,
  followed by the same dense ranking.
- Neo4j oracle: live graph discovery with the same supplied entities, followed by
  the same dense ranking.
- Neo4j extracted: graph discovery using the production query extractor.
- Flat extracted: the identical extracted entities applied to the flat records.
- Append-only hybrid diagnostic: preserve the dense candidate pool and append
  graph discoveries, then apply the same final unique-trial budget. This isolates
  the append-only policy; it is not an invocation or latency benchmark of the
  production retriever's mixed paper/trial and sibling-expansion path.

All arms score all 769 trial records and cap final candidate lists at 100.
Structured graph/flat arms enumerate all matches before ranking. This equalizes
final list budgets, not computation or source access. The dense arm already has
eligibility text; the structured arms additionally have parsed source relations.
Flat versus graph therefore isolates storage/query representation under explicit
predicates, while either versus dense measures access to structured relations.

Primary comparison: Neo4j-oracle minus flat-oracle mean nDCG@10.
Secondary: Neo4j-oracle minus dense mean nDCG@10. Also report fixed-denominator
P@10, recall@100, per-query rankings, graph/source disagreements and additional
query-work time. nDCG uses binary source labels, log2 discounts and the ideal
ranking of the entire source-labeled relevant set, including missed trials.
All trial IDs have defined binary source-predicate labels; there are no unjudged
trials within this scope. Nontrials are excluded from every ranked trial list.

Paired seeded bootstrap intervals are descriptive only: related source-derived
queries are not independent clinical samples. Model/text/vector/source hashes
bind each run. Vectors are checked against the text-keyed embedding cache and
source-generated chunks. Graph calls are strict, read-only and use no fallback;
Neo4j/source ID disagreements are recorded. No graph or vector writes occur.

Clinical matching coverage is reported separately using a synthetic profile:
how many complete source sections the current conservative numeric parser can
assess, and how many complete eligibility verdicts it produces. Coverage does
not measure correctness and cannot substitute for reviewed clinical labels.

Interpretation: a gain over dense alone supports structured relation retrieval
on these questions. A tie with the flat baseline supplies no evidence that a
graph database adds retrieval quality. Independently reviewed, held-out patient
profiles and atomic logical criteria remain necessary to establish clinical value.

Run:

```bash
uv run python -m clinical_trial_rag_copilot.eval.graph_value \
  --snapshot eval/pipeline_runs/20261116T070337Z
```

Detailed generated artifacts are ignored under `eval/graph_value_runs/`.

Protocol amendment: after the first exploratory run, the flat-extracted parity
control and query-interpretation traces were added. The rerun reuses the exact
frozen cases and labels; no retrieval or label tuning was performed. Both runs
are development evidence, not a prospectively held-out clinical test. Graph/source
differences involving dosage, salt, formulation or combination names are identity
contract differences requiring adjudication, not automatically incorrect clinical
links. This benchmark intentionally does not change identities after seeing scores.
