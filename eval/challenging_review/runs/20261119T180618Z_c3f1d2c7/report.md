# Retrieval evaluation report

**Gate status: PASS** — method `hybrid_planned`, cutoff 5.

Passing means only that the configured thresholds passed. Defaults are permissive; set project thresholds explicitly.

## Run

Source run: 2026-11-19T18:14:36.325817+00:00
Dataset fingerprint: `9bc344177164f64e6658dd1067809eb75a782df969c56aefce2841022089fb92`

Graph connected: **True**. Candidate budget: 10. Ranking is within document type.

Git revision: `32659ae9e1933cdb66971e5dcb35935567d01b93`; dirty working tree: `True`.

Index: `clinical-trial-copilot`; namespace: `oncology-parent-child-20261118t112241z`; embedding model: `BAAI/bge-small-en-v1.5`.

## Results

| Method | Queries | Hit@K | MRR@K | nDCG@K | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| dense | 24 | 50.0% | 0.420 | 0.440 | 147 | 319 |
| hybrid | 24 | 83.3% | 0.751 | 0.772 | 2834 | 57495 |
| hybrid_planned | 24 | 87.5% | 0.762 | 0.790 | 6168 | 14049 |

## By question category

| Method | Category | Queries | Hit@K | MRR@K |
|---|---|---:|---:|---:|
| dense | discovery | 4 | 50.0% | 0.375 |
| dense | evidence_design | 4 | 75.0% | 0.750 |
| dense | literature_mechanism | 4 | 75.0% | 0.750 |
| dense | negation_exception | 4 | 0.0% | 0.000 |
| dense | numeric_criteria | 4 | 0.0% | 0.000 |
| dense | typo_alias | 4 | 100.0% | 0.646 |
| hybrid | discovery | 4 | 50.0% | 0.375 |
| hybrid | evidence_design | 4 | 75.0% | 0.750 |
| hybrid | literature_mechanism | 4 | 75.0% | 0.750 |
| hybrid | negation_exception | 4 | 100.0% | 1.000 |
| hybrid | numeric_criteria | 4 | 100.0% | 1.000 |
| hybrid | typo_alias | 4 | 100.0% | 0.633 |
| hybrid_planned | discovery | 4 | 50.0% | 0.375 |
| hybrid_planned | evidence_design | 4 | 100.0% | 0.812 |
| hybrid_planned | literature_mechanism | 4 | 75.0% | 0.750 |
| hybrid_planned | negation_exception | 4 | 100.0% | 1.000 |
| hybrid_planned | numeric_criteria | 4 | 100.0% | 1.000 |
| hybrid_planned | typo_alias | 4 | 100.0% | 0.633 |

## Gates

- PASS: no_query_errors ({"name": "no_query_errors", "passed": true, "actual": 0})
- PASS: minimum_hit_rate ({"name": "minimum_hit_rate", "passed": true, "actual": 0.875, "threshold": 0.0})
- PASS: minimum_mrr ({"name": "minimum_mrr", "passed": true, "actual": 0.7618055555555555, "threshold": 0.0})
- PASS: graph_connected ({"name": "graph_connected", "passed": true})

## Queries needing inspection

- **challenge_01**: target `NCT07379476`, rank None. Find a randomized study adding local radiation for up to three remaining cancer sites after initial osimertinib treatment.
  Returned: NCT02759835, NCT03191149, NCT03521154, NCT06530719, NCT05089916
- **challenge_02**: target `NCT05215548`, rank None. Is there a study testing removal of the primary lung tumour after an initial course of afatinib in metastatic EGFR-mutated disease?
  Returned: NCT04206787, NCT06385483, NCT02191891, NCT01853826, NCT04795245
- **challenge_03**: target `NCT04685070`, rank 2. Find a single-arm phase two study of almonertinib given before and after surgery for potentially resectable stage three EGFR-mutated lung cancer.
  Returned: NCT06951464, NCT04685070, NCT05364073, NCT06300424, NCT06924398
- **challenge_13**: target `NCT07379476`, rank 3. Find the trial adding local ablative treatment after first-line osimertnib for EGFR-mutant NSCLC with at most three residual sites.
  Returned: NCT02759835, NCT04216121, NCT07379476, NCT03239340, NCT07279935
- **challenge_15**: target `NCT05215548`, rank 5. Find the metastatic NSCLC surgery study where patients first receive afatnib and then may have their primary tumour removed.
  Returned: NCT06159790, NCT05546866, NCT04206787, NCT07177105, NCT05215548
- **challenge_20**: target `42913055`, rank None. Find a lung adenocarcinoma review covering bypass signalling and histological transformation as causes of acquired resistance to targeted therapies.
  Returned: 42707604, 41921856, 43027820, 42780026, 42757013
- **challenge_22**: target `42959682`, rank 4. Find the retrospective study of 175 patients examining when chest radiation begins after osimertinib; what treatment window did it report?
  Returned: 42296617, 42714840, 42501006, 42959682, 42601977

## Definitions

Hit@K: known target found within K distinct documents. MRR@K: mean reciprocal target rank. nDCG@K: single-positive discounted rank, not graded clinical relevance. p50/p95: descriptive warm timings from this run.

## Limitations

- Default dataset is a convenience sample, not a representative clinical benchmark.
- hybrid uses fallback planning; hybrid_planned uses the application LLM planner and may incur API costs.
- Per-query query_plan records actual LLM/fallback behavior; planned latency includes planning. Token usage/cost and final answers are not measured here.
- Single source-backed target per query; other documents unjudged.
- Hit rate is known-item success, not exhaustive clinical recall.
- NDCG assumes one relevant target; no graded clinical labels.
- Rankings are evaluated within requested document type.
- Hybrid has additional graph candidates and sibling fetch costs.
- Graph candidates currently have no explicit relevance ORDER BY; rank metrics are diagnostic.
- Graph query exceptions can be swallowed by the production retriever; graph connectivity alone does not prove query success.
- One sequential warm run; latency is descriptive, not a load test.
- This is a single-target retrieval report, not an answer-quality or clinical-safety certification.
- Precision, exhaustive recall, and Ragas claim scores are not measured by this dataset.
