# Project backlog

## BL-001 — Natural-language relationship graph exploration

- **Status:** Backlog
- **Added:** 2026-11-20
- **Priority:** To be decided

### Purpose

Let users ask relationship questions in natural language and explore the matching
Neo4j subgraph, with links back to the underlying evidence.

Example: “Show trials studying drugs that target EGFR, and papers connected to
those drugs.” Supported questions must reflect relationships actually present in
the graph.

### Proposed first version

1. Add an **Explore graph** mode to the interface.
2. Extend the existing query-understanding foundation with a structured graph
   plan grounded in the actual schema and validated entity vocabulary.
3. Compile supported plans into parameterized Cypher in Python. Consider direct
   LLM-generated Cypher later if evaluated questions require greater flexibility.
4. Validate allowed labels, properties, relationships, and traversal directions;
   check queries with `EXPLAIN` and execute with read-only database credentials,
   timeouts, bounded traversal depth, and result limits.
5. Return structured nodes and edges with source identifiers, plus a short
   explanation. Let users select trials and papers to inspect source evidence.
6. Show the interpreted question and executed Cypher in an expandable panel.
   Make unresolved entities, unsupported requests, empty results, and truncation
   explicit.

Suggested integration: a dedicated graph planner and executor beside the existing
retrieval code, exposed through the API and Streamlit UI. Reuse entity grounding
from `retrieval/query_plan.py` where practical.

### Acceptance criteria

- Representative supported questions return the expected nodes and edges,
  including correct relationship direction and entity identity.
- Negation and unsupported relationships are handled explicitly rather than
  silently changing the question.
- Write operations are blocked by database permissions; query limits and
  timeouts are enforced.
- Graph results retain source identifiers and provide working evidence links.
- The interface distinguishes drug-target relationships from patient mutation
  requirements; eligibility claims require source eligibility evidence.
- Evaluation measures result correctness as well as valid Cypher, and covers
  ambiguous names, missing entities, empty results, and expensive queries.

### Later extensions

- Evaluate schema-grounded direct Text2Cypher against the structured-plan baseline.
- Consider feeding validated graph results into answer generation after the
  standalone explorer has been evaluated.
