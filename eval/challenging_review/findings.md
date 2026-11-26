# Challenging retrieval and answer review — 2026-11-19

The planner provides a small known-target ranking gain on this development set,
but does not solve broad discovery. One ranking success fails at context assembly.
Do not interpret the runner's default PASS as a quality acceptance decision.

## Protocol and artifacts

- 24 questions, four per category, across four trials and six papers.
- 16 queries omit document identifiers; eight ask explicit trial-ID questions.
- Source excerpts were checked before execution and frozen in `cases.jsonl`.
- The same cases were evaluated with dense, fallback hybrid, and planned hybrid.
- Retrieval report: `runs/20261119T180618Z_c3f1d2c7/report.html`.
- Raw rankings/plans: the run's `retrieval_metrics.json`.
- Eight selected questions were separately run through the actual copilot with
  `top_k=10`, saving full answers and contexts in `answers/`.
- The separate answer runs make fresh planner calls, so their plans need not
  match the retrieval-only run. No answers or labels were tuned after scoring.

This is an assistant-authored, source-checked development diagnostic, not a
held-out or independently reviewed clinical benchmark. Some topics were used in
prior pilots. Related questions share source documents. Each question has one
known target; other results are unjudged and may also be relevant. Source records
were evaluated as stored, without revalidating live registry/publication pages.
These scores cannot be compared as improvement percentages against the easier
40-title benchmark because the question sets differ.

## Retrieval

Known target present in top five, within requested document type:

| Category | Dense | Hybrid | Planned hybrid |
|---|---:|---:|---:|
| Discovery paraphrases | 2/4 | 2/4 | 2/4 |
| Numeric criteria, with trial ID | 0/4 | 4/4 | 4/4 |
| Negation/exceptions, with trial ID | 0/4 | 4/4 | 4/4 |
| Misspellings/aliases | 4/4 | 4/4 | 4/4 |
| Literature mechanisms | 3/4 | 3/4 | 3/4 |
| Research design/evidence interpretation | 3/4 | 3/4 | 4/4 |
| Total | 12/24 | 20/24 | 21/24 |

| Metric | Dense | Hybrid | Planned hybrid |
|---|---:|---:|---:|
| MRR@5 | 0.4201 | 0.7514 | 0.7618 |
| Median retrieval seconds | 0.147 | 2.834 | 6.168 |
| p95 retrieval seconds | 0.319 | 57.495 | 14.049 |

The eight ID lookups explain the hybrid-vs-dense hit-count gain. Dense has no
exact-ID lookup; hybrid does. These are complete system comparisons, not proof
of a graph advantage. Candidate budgets also differ: dense fetches ten chunks;
hybrid inspects a larger candidate pool and supplemental graph evidence.
For the sixteen queries without IDs, results are 12/16, 12/16, and 13/16.

Planned retrieval used an LLM plan in 17/24 cases and fell back in 7/24. Its only
additional top-five target was challenge_22 (radiotherapy timing paper, PMID
42959682), at rank four. Its plan classified this as `find_trials`, despite also
requesting literature abstracts. That result did not translate into a usable
answer; see below.

Three planned-hybrid misses at five:

- challenge_01: oligoresidual-site radiation after osimertinib. Target absent
  even from top ten. Similar trials returned, but not the known source.
- challenge_02: primary-tumour surgery after afatinib. Target ranks sixth.
  This is a ranking miss at five, not complete failure to retrieve the trial.
- challenge_20: resistance-mechanism review. Target absent from top ten;
  other reviews remain unjudged, so this alone does not show all results are bad.

No query exceptions were recorded, but latency tails are material: fallback
hybrid took about 138 seconds on challenge_08 and 66 seconds on challenge_06;
planned hybrid took about 70 seconds on challenge_06. One sequential run cannot
attribute this to a specific dependency or establish stable p95 performance.

## Full-answer review

Assistant inspection against the frozen source excerpts; no independent judge
or clinician review. All eight guardrail statuses were PASSED, which did not
guarantee completeness or semantic support for every claim.

| Case | Finding |
|---|---|
| 05: age/ECOG/metastasis | Requested facts correctly stated: 18–75, ECOG 0–1, no systemic metastasis. |
| 08: mutation/performance status | Correct exon 19 deletion or L858R and ECOG <=1. |
| 09: prior afatinib exception | Correct 6–12-week exception, but wording generalizes the rule to afatinib users and could more clearly say this criterion alone does not establish overall eligibility. |
| 10: wildtype requirement | Correctly states activating EGFR mutations are excluded. |
| 11: asymptomatic CNS metastases | Correct permission and imaging recommendation; adds “to ensure stability,” a rationale not stated in the cited excerpt. |
| 21: computational daidzein evidence | Correctly identifies computational work, but claims there is currently no clinical trial evidence anywhere, unsupported by the supplied study, and adds an unrelated trial. |
| 22: retrospective radiation timing | Failed to answer despite target PMID in retrieved paper IDs: target abstract and its reported timing were absent from final context. The model appropriately acknowledged insufficient supplied evidence, but the pipeline failed. |
| 24: SMARCA2 negative findings | Correctly preserves absence of recurrent hotspots and consistent hypermethylation, including sample sizes. |

All selected supporting excerpts were present in context for seven of eight
questions. Exact-quote presence is only a diagnostic, not a semantic accuracy
score. In case 22, the generic phrase “175 patients” matched somewhere in the
context, but the target PMID, retrospective-design phrase, and reported timing
were absent. This illustrates why keyword presence alone is insufficient.

Four answers had no issue identified in this limited review; three had wording,
scope, or support concerns; one failed through missing evidence. These counts
are diagnostic judgments, not a generalized answer-accuracy estimate.

## Priorities from the evidence

1. Ensure selected paper results contribute their actual abstracts to context;
   add regression coverage for a graph-discovered paper missing from dense hits.
2. Diagnose planner fallback causes and correct exact-match entity validation.
   Disabling clarification removes empty results but leaves those mapping issues.
3. Evaluate ranking improvements on discovery cases, preserving these failures
   as development regressions and reserving new topics for held-out testing.
4. Constrain answer scope: absence from supplied evidence is not proof of global
   absence; distinguish a single criterion from full patient eligibility.
5. Investigate multi-second/minute retrieval tails with per-dependency timings.

README files and production retrieval behavior were not changed for this study.
Token usage and monetary cost are not instrumented by this runner; paid planner
and answer-generation calls were made.

## Completed Ragas evaluation

Saved report: `ragas_runs/20261119T183521Z_37f6d81c/report.json`.
All eight saved answers were scored without regenerating answers or replacing
retrieved contexts. Ragas 0.4.4 used judge `gpt-5.4-mini-2026-03-17` for faithfulness
and factual correctness (F1). The run completed 48 judge requests; estimated
judge usage was $0.109587 under the runner's configured rates. This excludes
earlier retrieval/generation costs and is not a provider billing statement.

| Case | Faithfulness | Factual correctness F1 |
|---|---:|---:|
| 05: age/ECOG/metastasis | 1.00 | 0.89 |
| 08: mutation/performance status | 1.00 | 0.86 |
| 09: prior afatinib exception | 1.00 | 0.57 |
| 10: wildtype requirement | 1.00 | 1.00 |
| 11: asymptomatic CNS metastases | 0.80 | 0.50 |
| 21: computational daidzein evidence | 1.00 | 0.46 |
| 22: retrospective radiation timing | 1.00 | 0.00 |
| 24: SMARCA2 negative findings | 1.00 | 0.91 |
| Mean, eight scored cases | 0.975 | 0.64875 |

Interpretation:

- High faithfulness is not evidence of answer completeness. Case 22 declined to
  answer because the selected context lacked the required paper. Its 1.00
  faithfulness and 0.00 correctness illustrate the distinction.
- Case 21 received full faithfulness despite the earlier source review finding
  an unsupported global claim about the absence of clinical trial evidence.
  The automated judge did not reliably reflect that concern in its score.
- Case 11's lower faithfulness is consistent with concerns from source review,
  but claim-level judge explanations were not saved, so the exact cause cannot
  be attributed confidently from these aggregate scores alone.
- Correctness is reference-dependent: low scores can reflect omissions, scope
  differences, or judge errors, not only false facts. Do not present 0.649 as
  the proportion of clinically correct answers.

References in `ragas_samples.jsonl` are source-backed assistant drafts written
after the answers had been inspected, not independent pre-registered labels.
They include qualification and scope requirements, which can affect F1. They
were frozen before Ragas scoring and were not changed to improve scores.
This small selected sample covers only eight of the 24 retrieval questions.
No Ragas context precision or context recall metric was run; these two metrics
evaluate saved answers, complementing the earlier retrieval measurements.

The evidence still prioritizes fixing paper-to-context delivery, followed by
answer scope/qualification and planner reliability. Preserve this run as a
development baseline; use new independently reviewed questions for validation.
