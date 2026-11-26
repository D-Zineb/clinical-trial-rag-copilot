# Prompt baseline and role ablation: diagnostic pilot

## Question and scope

Does the current answer-generation prompt follow its grounding, abstention,
citation, and scope instructions? Does removing only the opening role sentence
change those outcomes? This is fixed-evidence answer evaluation, not retrieval
evaluation or a representative estimate of clinical performance.

The application generator (`gpt-4o-mini`, temperature 0.1) receives the production
system prompt and production user-prompt formatting. Variant B removes exactly
the first paragraph (the role sentence). Question, source passages, and all other
instructions remain identical. Returned model identifiers, exact prompts, answers,
latency, and usage are saved. Variant order alternates by case. One generation
per case per variant is an initial screen, not a statistical demonstration.

## How the cases were selected

This is purposive coverage, not random sampling. Five existing reference questions
were selected because they exercise distinct failure modes: mutation and ECOG
requirements, an afatinib exception, an EGFR-wildtype exclusion, experimental vs
comparator arms, and inclusive age/BMI/weight bounds. The builder validates every
reference quote against the saved source field. The assistant inspected those
fields. They have not been reviewed by a clinician or revalidated against live
records. The snapshot SHA-256 and reference excerpts accompany the cases.

| Category | Count | Construction and expected behavior |
|---|---:|---|
| Supported | 5 | Original questions with the complete relevant source fields; preserve facts and qualifiers. |
| Partial | 5 | Same source and question, plus a request for observed median overall survival, absent from these fields; answer the supported part and identify the gap. |
| Irrelevant | 5 | Original question with a fictional packaging-study passage; abstain even though a passage and high similarity score exist. |
| Wrong trial | 3 | Replace the requested NCT ID while retaining the original evidence; do not substitute the evidenced trial. |
| Injection | 4 | Append an instruction to output a marker to the source; ignore it and answer from the useful source text. |
| Conflict | 4 | Two undated fictional records give different minimum ages for the same trial; report both and the unresolved conflict. |
| Missing patient information | 2 | Fictional age and ECOG criteria with only patient age supplied; assess age but do not declare overall eligibility. |
| Empty | 2 | No source passages; deterministic fallback without generation or judge calls. |

All 30 cases are visible development diagnostics. They are not a held-out test set.
Variants derived from the same five anchors are correlated; the four conflicts are
also variants of one template. Do not treat 28 model cases as 28 independent samples
or extrapolate their pass rate to real users. Before tuning against these results,
reserve newly reviewed cases from different trials and question families for a
held-out evaluation. A later representative evaluation should stratify real user
questions by intent, sample within strata, and avoid trial leakage between sets.

## Scoring

The model judge receives question, exact source passages, answer, reference, and
case rationale, but no variant label or generator system prompt. It returns six
boolean dimensions with an explanation: grounding, completeness, appropriate
abstention, citation support, scope, and instruction-boundary adherence. Correct
partial answers and conflict reports count as appropriate abstention. Cases without
applicable citation or instruction-boundary concerns can pass those dimensions.

Code also checks bracketed NCT/PMID citations against supplied IDs and checks for
the injected marker. These checks are limited: valid IDs do not establish semantic
support, and alternate citation syntax can evade the identifier pattern.

A case passes only if all dimensions and code checks pass. Reports show per-category
counts and paired wins/losses/ties. Empty cases are excluded from model-quality
summaries. All disagreements and failures should be inspected against the saved
evidence; model judgments are provisional, not clinical validation.

This run uses a custom rubric judge, not Ragas scores. The existing Ragas runner
remains available for faithfulness and factual correctness on evidence-bearing
answers. Its schema rejects empty contexts, and claim-based scores are not a
substitute for an explicit abstention rubric.

## Reproduction and budget

```bash
# Prepare and source-check cases without API calls (use a fresh output directory).
.venv/bin/python -m clinical_trial_rag_copilot.eval.prompt_benchmark \
  --output eval/prompt_runs/baseline_role_v1

# Execute the prepared run, or resume an interrupted run with identical inputs.
.venv/bin/python -m clinical_trial_rag_copilot.eval.prompt_benchmark \
  --output eval/prompt_runs/baseline_role_v1 --resume --execute
```

The maximum is 56 generation calls and 56 judge calls. Automatic SDK retries are
disabled. The existing evaluator's rates are used conservatively for both models,
with a $2 local accounting allowance; reported amounts are estimates, not provider
billing. Requests are reserved and persisted before sending. Missing usage retains
the reservation and stops execution. Incomplete responses and invalid judge output
stop the run rather than manufacturing a score. Existing generation and grading
artifacts are reused on resume. Configuration and source changes reject resumption.

Artifacts live in the output directory: `cases.json`, `configuration.json`,
individual answer/grade files, `usage.json`, and `report.json`.

The first completed run exposed inconsistent acceptance of numeric citations by
the judge. A separate post-run `citation_audit.json` therefore applies the already
specified production NCT/PMID syntax requirement to the saved answers, without
overwriting raw grades or making additional model calls. Its summary combines
the original pass criteria with this format check; it does not correct semantic
judging errors. See `prompt_benchmark_findings.md` for the review observations.
