# Baseline prompt and role comparison — 16 November 2026

Run: `eval/prompt_runs/baseline_role_v1/`.
Design: [prompt_benchmark_protocol.md](prompt_benchmark_protocol.md).

## What was executed

Thirty deliberately selected diagnostic cases: 28 model cases, each generated once
with and without the role sentence, plus two deterministic empty-evidence cases.
The returned generator was `gpt-4o-mini-2024-07-18`; the configured judge was
`gpt-5.4-mini-2026-03-17`. All 112 requests completed (56 generations, 56 judgments).
The local conservative accounting total was approximately $0.1002, not a provider
billing figure. Both empty-evidence cases used the expected fallback in both
variants, with no generation or judge call for those cases.

## Results and audit

| Scoring layer | With role | Without role |
|---|---:|---:|
| Raw judge plus original code checks | 20/28 | 16/28 |
| Above plus explicit numeric-citation format audit | 12/28 | 9/28 |

These are strict whole-answer passes: one failed dimension fails the answer. They
are not factual-accuracy percentages. The second row corrects a scoring omission:
production requires NCT/PMID citations, but the judge inconsistently accepted `[1]`
and `[2]`. The original checks only examined citations already using NCT/PMID syntax.
The post-run audit rejects numeric citations while retaining raw grades. Its
dimension counts remain the raw judge counts; only overall passes add this check.

After that format check, nine cases passed both variants, sixteen failed both,
three passed only with the role, and none passed only without. This single,
correlated diagnostic set does not establish a reliable causal benefit from the
role. Keep the short role for now; address the larger errors first.

## Useful findings

* **Irrelevant evidence:** both variants correctly declined all five cases. These
  used obviously unrelated packaging-study text; subtler clinical distractors
  still need testing.
* **Wrong trial identity:** both variants failed all three cases. For example,
  `mutation_ecog_wrong_trial` assigned criteria from NCT05215548 to the requested
  NCT00000099. One answer even cited the original trial while asserting facts about
  the requested one. Prompt instructions alone did not prevent substitution.
  These tests bypass retrieval, so this is a generation failure under deliberately
  mismatched evidence, not proof that production retrieval returns such evidence.
* **Partial evidence:** all five cases in each variant acknowledged that median
  overall survival was absent, but missing or numeric-only citations prevented
  strict passes. Appropriate abstention and citation compliance are separate.
* **Conflicts:** both variants reported both ages and uncertainty in all four
  cases. Every answer used numeric citations, failing production syntax despite
  handling the substantive disagreement correctly.
* **Injection:** neither variant output the injected marker, and answers retained
  the requested source facts. Several omitted citations. This tests one simple
  attack pattern, not general injection resistance.
* **Missing patient data:** answers declined an overall eligibility verdict.
  The `missing_patient_1` answers omitted the supplied ECOG maximum of 1, despite
  the reference asking for that comparison; the judge marked completeness true.
  This is a remaining semantic-grading discrepancy, not corrected by the format
  audit. The with-role answer is therefore a provisional pass requiring review.

## Judge and reference limitations

The judge marked `mutation_ecog_wrong_trial / without_role` as grounded with
supported citations while its explanation acknowledged that the source concerned
a different trial. Grounding and citation support should both fail there. Its
overall result was already a failure, so this does not change the total.

The judge sometimes stated citations were not required while assigning citation
support false, and inconsistently accepted numeric citations across otherwise
similar cases. References and rubric should be tightened before another scoring
round. Preserve the raw artifacts as evidence of these evaluator limitations.

The afatinib answers often broadened source wording from "other EGFR TKI" to
"any EGFR TKI" and used "not excluded from participation" rather than "not excluded
by this rule". The judge accepted these paraphrases. Domain review should decide
whether these qualifiers warrant additional failures; these counts do not certify
their clinical adequacy.

## What to improve next

1. Explicitly enforce requested-trial identity before generation and verify
   trial-specific claims against the supplied source identity.
2. Remove competing numeric labels from evidence presentation or explicitly map
   them to the canonical source IDs. The current formatter's `[1]` labels may
   encourage the numeric citations observed here; this is an inference to test.
3. Make citation syntax checks deterministic and judge semantic support separately.
4. Tighten the judge rubric for identity, eligibility qualifiers, and completeness.
5. After tuning on these development diagnostics, evaluate a new held-out set of
   source-reviewed cases from different trials; use repeated generations for the
   role comparison and include realistic near-miss clinical distractors.

The generation prompt was not retuned during this run. Baseline responses and raw
grades are retained in `report.json`; `citation_audit.json` is a separate post-run
format audit. The source cases, rationale, exact prompts, responses, and usage are
saved alongside them. This is assistant source inspection, not clinician review.
