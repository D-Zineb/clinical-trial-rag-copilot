# Five-case Ragas pilot: findings

Completed 2026-11-16. This is a diagnostic pilot, not a clinical validation or a release gate.

## Inputs and configuration

- Five targeted lookup questions across three trial records, defined before generation in
  [ragas_pilot_references.jsonl](cases/ragas_pilot_references.jsonl).
- Reference excerpts checked against the local `20261116T070337Z` trial snapshot; the full file
  SHA-256 is recorded in each captured sample. Assistant-checked, not clinician-reviewed.
- Existing live Neo4j/Pinecone retrieval and existing prompt, top_k=3, with a budgeted
  `gpt-5.4-mini-2026-03-17` generator override. This is not a test of the application's default
  generator model. The judge uses the same model, creating possible shared-model bias.
- Source references come from the local snapshot; live indexes were not frozen or rebuilt.
  Saved contexts make this evaluation replayable, but another retrieval run can differ.
- Ragas 0.4.4, Faithfulness and FactualCorrectness in F1 mode. Full evidence preserved.
  Judge allowance: $1, 60 requests, 100,000 conservative input-token allowance, 4,096 output tokens.

## Scores and manual inspection

| Case | Faithfulness | Factual correctness F1 | Target trial in retrieved top-3 | Inspection of the requested answer |
|---|---:|---:|---|---|
| Mutation + ECOG | 0.8462 | 0.36 | Yes | States exon 19 deletion or L858R and ECOG ≤1, matching the reference |
| Initial afatinib exception | 1.0000 | 0.32 | Yes | States the 6–12 week exception, matching the reference |
| EGFR wildtype eligibility | 1.0000 | 0.28 | Yes | Correctly states the snapshot's wildtype-only restriction |
| Comparator treatments | 1.0000 | 0.32 | No | Acknowledges missing target-trial evidence; does not supply the requested treatments |
| Age/BMI/weight bounds | 1.0000 | 0.41 | Yes | States all three bounds, matching the reference |
| Mean | 0.9692 | 0.338 | 4/5 | Small diagnostic set only |

Manual inspection here concerns the narrow requested facts, not every additional claim in the
long generated reports. Do not equate 4/5 target-ID presence with complete evidence recall.

## Interpretation

**Grounding and successful answering are different.** The comparator response has faithfulness
1.0 yet fails to answer the question. It discusses the retrieved trials and acknowledges the
requested trial is missing. The source snapshot contains the requested comparator information;
retrieval did not supply the target trial for that question. A high grounding score cannot
establish that retrieval or the end-to-end answer succeeded.

**The answer/reference scope is mismatched.** The application prompt requires five sections,
including pharmacology, safety, demographics, and study arms, even for a narrow question. The
references contain only the requested facts. FactualCorrectness checks answer claims against
that shorter reference, so extra claims can reduce precision even if supported by retrieved
text. This is a plausible explanation for the low F1 scores despite four answers containing
the requested facts. The runner saves aggregate scores, not claim-level judge rationales, so
we cannot attribute each penalty to a particular claim from these artifacts alone.

Do not reinterpret F1=0.338 as “only 34% of answers are medically correct.” Also, nonzero F1
on the failed comparator answer does not mean it supplied the experimental/comparator regimens.
The scores need calibration against human judgments and better alignment of answer scope.

**The references remained fixed.** We did not expand references after reading outputs or change
retrieval to make the pilot pass. Two questions about the same trial illustrate query sensitivity:
including the drug name retrieved NCT07821684; the comparator question with only its ID did not.

## Operational findings and repair

The first generated answer exposed a guardrail crash. The online verification implementation
consumed the trial result outside its loop, queried papers/interactions after session closure,
and returned an undefined variable. It now checks every citation within the open session and
returns an explicit warning on database-query failure without claiming successful verification.
Regression tests exercise multiple trial citations, paper and interaction queries, no citations,
and database failures. The full suite passed: 103 tests. Subsequent evaluator-option changes
also passed the 16 focused evaluator/guardrail/API tests.

Two captured answers still encountered transient Neo4j routing failures during guardrail checks
(wildtype and comparator cases); both retain WARNING status. That operational failure is
separate from the raw-answer Ragas scores. The guardrail remains a limited graph check, not a
clinical correctness validator.

## Cost

| Activity | Completed requests | Calculated cost, USD |
|---|---:|---:|
| Generation, including the first interrupted pipeline attempt | 6 | 0.03850275 |
| Ragas judging | 30 | 0.11168175 |
| Total for this pilot | 36 | 0.15018450 |

Judge usage: 55,669 input tokens and 15,540 output tokens. All judge requests completed, with
no unresolved reservations. Costs use configured standard list rates, before taxes and without
cached-input discounts; billing-dashboard charges can differ. Database/AWS costs are excluded.
The earlier fictional demo cost $0.0076125 separately, bringing these two runs together to
$0.157797 in calculated OpenAI usage.

## Artifacts

- [Saved samples](generated/ragas_clinical_pilot_v1/samples.jsonl): actual answer, exact context,
  reference, source excerpts/hash, retrieved IDs, and guardrail status.
- [Generation accounting](generated/ragas_clinical_pilot_v1/generation_usage.json).
- [Ragas report](ragas_runs/20261116T154826Z_3f8a8516/report.json).
- [Learning and reproduction guide](ragas_guide.md).

Generated artifacts are local and ignored by Git. These links work in the current checkout;
share the artifacts separately if someone needs to inspect the recorded run elsewhere.

## Next experiment

1. Add exact trial-ID retrieval handling and test the comparator question again with the
   original references, preserving this baseline.
2. Make narrow lookup questions produce focused answers, then rerun the same five cases.
3. Inspect judge disagreements with reviewed labels before expanding the dataset or setting
   automated pass/fail thresholds. For a broader clinical benchmark, obtain domain review
   and include missing evidence, contradictory evidence, and more varied question types.

These follow-up improvements were not part of this baseline pilot. The subsequent implementation
and unchanged-reference rerun are documented in [the follow-up comparison](ragas_pilot_comparison.md).
