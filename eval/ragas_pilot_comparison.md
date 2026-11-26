# Follow-up pilot: exact trial lookup and focused answers

Completed 2026-11-16. Baseline: [original pilot findings](ragas_pilot_findings.md).

## Changes

1. Explicit, case-insensitive NCT identifiers now trigger direct source-text lookup. Confirmed
   exact matches rank before semantic/graph candidates, in query order. Source text is reused
   for dossier expansion; nonexistent IDs receive a warning rather than an invented match.
   If dense search fails but exact source text exists, the exact evidence remains usable.
   Result limits still apply, and sibling expansion respects top_k (up to three dossiers).
2. The synthesis prompt now matches answer scope to question scope. Narrow lookups receive
   concise answers with citations and essential bounds, exclusions, and exceptions. Longer
   structured answers remain available when requested. The forced five-section format is removed.

The generator, judge, five questions, reference answers, source hashes, and evaluation settings
were held fixed. Live database retrieval can change between runs, so this is not a fully isolated
causal experiment. The baseline artifacts were preserved and no references were rewritten.

## Results

| Case | Faithfulness before → after | Factual correctness before → after |
|---|---:|---:|
| Mutation + ECOG | 0.8462 → 1.00 | 0.36 → 0.67 |
| Initial afatinib exception | 1.00 → 1.00 | 0.32 → 1.00 |
| EGFR wildtype eligibility | 1.00 → 1.00 | 0.28 → 0.86 |
| Comparator treatments | 1.00 → 1.00 | 0.32 → 0.00 |
| Age/BMI/weight bounds | 1.00 → 1.00 | 0.41 → 1.00 |
| Mean | 0.9692 → 1.00 | 0.338 → 0.706 |

- Requested trial in top-three results: **4/5 → 5/5**. Every requested trial ranks first after
  the change; this is exact-ID presence, not complete clinical evidence recall.
- Generated answer characters across five cases: **13,032 → 1,202**, about **91% shorter**.
- Manual inspection of the requested facts: all five updated answers match the source-checked
  expected facts. This is assistant inspection, not clinician review or a statement about all
  possible questions.
- All five updated guardrail statuses are PASSED; the earlier two transient routing failures
  did not recur. This does not establish that database availability has been fixed.

The comparator response now states the experimental telisotuzumab adizutecan treatment and
both allowed standard-of-care options: docetaxel alone or docetaxel plus ramucirumab. Previously
it could not answer because the requested trial had not been retrieved.

## Why the comparator factual score is zero

We preserved that zero in the reported benchmark. A separate logged diagnostic rerun reproduced
it and exposed the claim-level decisions. It did not replace the benchmark score or change labels.

The answer includes the trial ID and IV administration. Its short reference names the treatments
but omits both those details. Ragas decomposed the answer into three bundled claims, each including
NCT07821684 and IV. The judge marked each unsupported by the reference for those missing details.
In the reverse direction, it judged **all three reference treatment claims supported by the answer**.

The factual-correctness implementation compares response against reference; it does not use the
retrieved source context or question to fill gaps in that reference. Its F1 calculation receives
zero supported response claims here, producing zero even though the expected treatments appear
in the answer. The faithfulness metric independently judged all answer claims supported by context.

This diagnostic supports a concrete reference-scope mismatch, not a finding that the regimen names
are incorrect. It also shows why a model score cannot substitute for review. Any next reference-set
version should make trial identity explicit and define how source-supported additional detail is
handled. Keep this baseline and do not silently rewrite labels to raise scores.

## Cost and validation

| Follow-up activity | Calculated USD |
|---|---:|
| Generate five answers | 0.019647 |
| Judge five answers | 0.04619925 |
| Separate comparator diagnostic | 0.0042885 |
| Total follow-up | **0.07013475** |

The comparable generation-plus-judging run cost $0.06584625, versus $0.1501845 for the baseline
(which included one generation interrupted by a guardrail crash). Costs use reported tokens and
configured list rates, exclude AWS/database charges and taxes, and may exceed billed totals if
cached-input discounts apply. Across the fictional demo, baseline pilot, follow-up, and diagnostic,
calculated OpenAI usage is $0.22793175.

**108 tests passed.** New regression cases cover an exact-ID miss in semantic retrieval, exact
source text appearing in the actual prompt, case normalization, multiple/duplicate IDs, unknown
IDs, result limits, malformed IDs, and dense-search failure. Existing retrieval/API tests pass.
No additional paid calls are needed to replay the saved scores with the same configuration.

## Artifacts

- [Updated answers and evidence](generated/ragas_clinical_pilot_v2/samples.jsonl)
- [Updated score report](ragas_runs/20261116T160323Z_4a7c8914/report.json)
- [Comparator diagnostic prompts and judgments](generated/ragas_clinical_pilot_v2/comparator_audit.json)
- [Machine-readable comparison and code hashes](generated/ragas_clinical_pilot_v2/comparison.json)

Generated artifacts remain local and ignored by Git. Both pilots use assistant-checked labels and
the same generator/judge model, and include only five targeted lookup questions. These results
justify the implemented fixes but do not establish clinical reliability or generalization.
