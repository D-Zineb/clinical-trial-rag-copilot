# Learning guide: Ragas answer evaluation

## 1. What we added and why

Our existing retrieval tests ask: did the right trial/paper appear, and how high was it ranked?
They measure Hit@k, recall, MRR, and related retrieval properties. They do not establish whether
an answer invented an age limit, reversed an exclusion, or omitted an important fact.

The new runner, `src/clinical_trial_rag_copilot/eval/ragas_eval.py`, evaluates saved answers.
Ragas defines the scoring procedure and generates the judging prompts. OpenAI supplies the
model that decomposes and checks the claims. We use Ragas 0.4.4, locked in `uv.lock`, and a
fixed GPT-5.4 mini snapshot. We retain retrieval evaluation separately.

This version uses the `SingleTurnSample` metric API. Ragas emits deprecation warnings
for those imports because its next major release moves metrics to `collections`. The
exact version pin keeps the tested API stable; upgrading it requires adapting the
judge interface and rerunning the integration tests.

Data flow:

```text
Question -> existing retriever -> evidence -> existing generator -> answer
                                   |                                |
                                   +------ saved evaluation row ----+
                                                     |
Independent reviewed reference answer --------------+
                                                     |
                                  Ragas -> budgeted OpenAI judge
                                                     |
                                       scores + usage + report
```

No database calls, re-embedding, or answer generation occur in the Ragas runner.
This separation lets us reuse the exact same saved answers and evidence when evaluating.

## 2. The four inputs

Each JSONL line is one JSON object. JSONL allows one record per line, without a surrounding list.
Required fields are:

| Field | Meaning |
|---|---|
| `id` | Unique identifier for tracking the example |
| `user_input` | Original question |
| `response` | Actual generated answer, before the UI adds links and a guardrail banner |
| `retrieved_contexts` | List of evidence strings actually supplied to that generator |
| `reference` | Independently prepared, reviewed expected answer |

Additional metadata, such as source snapshot, generator model, review status, and retrieval
configuration, is preserved in the saved input artifact. The scorer uses only the four text
inputs. Do not copy the generated answer into `reference`: that would make an incorrect answer
its own answer key. Do not replace `retrieved_contexts` with the ideal reference evidence:
that would hide retrieval failures.

The two records in `eval/cases/ragas_demo.jsonl` are **fictional software examples**. The source
allows ages 18–65. One answer repeats that correctly; the other changes 65 to 80. These examples
teach the workflow, not the clinical quality of the application. Actual scores depend on how
the judge decomposes claims; an incorrect answer does not necessarily score exactly zero.

An older `context_pilot.py` draft reference incorrectly expands “AF ablation” into
“non-small cell lung cancer ablation.” We deliberately do not import those draft references.
Review source-backed labels before using them as a benchmark.

## 3. What the metrics mean

### Faithfulness: is the answer supported by its supplied evidence?

Ragas decomposes the generated response into statements, then asks the judge whether each
statement follows from the retrieved context. Roughly:

```text
faithfulness = number of supported answer statements / number of answer statements
```

A score of 1 means all extracted statements were judged supported. It does not mean the
retrieved source itself is true, that the answer is complete, or that an eligibility decision
is clinically valid. An incomplete answer can be faithful. If no score can be computed,
we record an error rather than silently treating it as zero or success.

### Factual correctness: does the answer match the reference?

We use Ragas FactualCorrectness in F1 mode. It decomposes the answer and reference into claims
and checks entailment in both directions. Precision penalizes unsupported/incorrect answer
claims; recall penalizes omitted reference claims. F1 combines both:

```text
F1 = 2 * precision * recall / (precision + recall)
```

This is semantic claim matching, not exact string matching. A paraphrase can receive full
credit. Reference quality determines what this metric rewards. Both metrics are model judgments,
not clinical guarantees. Manually review disagreements and avoid imposing release thresholds
until we have a representative reviewed dataset.

The selected metrics do not require an embedding model. One record causes several model
requests: claim extraction and evidence checks are separate operations. Ragas can also make
JSON-repair requests. Every one passes through the same budget checks.

## 4. Installation and credentials

From the repository root:

```bash
uv sync --extra eval
```

Ragas is an optional dependency so ordinary application installs need not include the evaluator.
Use `--extra eval` with `uv run`, too; otherwise uv may synchronize without the optional packages.

Put the key in the root `.env` (already ignored by Git):

```dotenv
OPENAI_API_KEY=your_private_key
```

The CLI loads that exact file only for an executing run. Existing environment variables take
precedence. It never prints the key. Dry-run does not require one. The judge endpoint is pinned
to OpenAI, and Ragas analytics are disabled by this module.

The existing application already selects its answer generator based on `OPENAI_API_KEY`.
Adding the key can therefore enable paid answer generation when you run the application.
The evaluator's budget covers its own judge calls only, not application queries or other processes.

## 5. Validate without spending

```bash
uv run --extra eval python -m clinical_trial_rag_copilot.eval.ragas_eval \
  --samples eval/cases/ragas_demo.jsonl
```

The default is dry-run. It validates the dataset, prints the model/metric/limit configuration,
and exits. It does not contact OpenAI, instantiate the judge, or produce invented scores.
It checks all rows for schema errors and duplicate IDs, then selects the first `--limit` rows
(default 20). Empty contexts and missing references are rejected. Input is never silently truncated.

## 6. Run a small paid smoke test

Only when you intend to spend API credit:

```bash
uv run --extra eval python -m clinical_trial_rag_copilot.eval.ragas_eval \
  --samples eval/cases/ragas_demo.jsonl \
  --limit 2 --budget-usd 0.25 --max-calls 20 --execute
```

This permits up to $0.25 of locally accounted judge requests, rather than promising a complete
run for that amount. A conservative reservation can stop it early. The model must be available
to your API project. A successful mock test does not establish live model access.

For a reviewed pilot, replace the demo path with your own JSONL file:

```bash
uv run --extra eval python -m clinical_trial_rag_copilot.eval.ragas_eval \
  --samples eval/generated/ragas_samples.jsonl \
  --limit 20 --budget-usd 1 --max-calls 160 --execute
```

If a run stops, inspect the report before increasing limits. These amounts are spending
allowances, not predicted charges. The original conversational estimate was only illustrative;
actual Ragas prompts may be larger than the assumed token counts.

## 7. How spending controls work

We use standard, uncached list rates checked on 2026-11-16: $0.75 per million input tokens and
$4.50 per million output tokens. See https://developers.openai.com/api/docs/models/gpt-5.4-mini.
Pricing is explicit in the runner and must be reviewed when changing models or when prices change.
The model is intentionally not a free-form CLI parameter: changing it without changing rates
would invalidate our accounting.

Before every request, `JudgeBudget.reserve()`:

1. Bounds prompt tokens conservatively using UTF-8 bytes plus 1,024 tokens for framing.
2. Rejects a prompt over the default 24,000-token allowance instead of cutting off evidence.
   `--max-input-tokens` can raise this conservative allowance for full trial dossiers;
   the same dollar budget still applies.
3. Reserves the input bound plus the maximum 2,048 output tokens (configurable).
4. Refuses the request if the run's remaining dollar or call allowance is insufficient.

Requests are serial, even when Ragas internally schedules multiple operations. The OpenAI SDK
has automatic retries disabled and a 60-second request timeout; Ragas transport retries are
limited to one attempt. JSON repairs still pass through the budget. Reasoning effort is set
to `none`, and `max_completion_tokens` bounds output.

On success, reported prompt and completion token counts replace the reservation. Output counts
include any billable reasoning tokens reported by the provider. Cached-input discounts are
not subtracted, so our accounting can be higher than the bill. A failed/uncertain request keeps
its entire reservation. A truncated or refused response is charged but never treated as a score.

This is a conservative local guard based on stated prices and a token bound, not an account-wide
billing guarantee. Taxes, other processes, changed pricing, and a process interrupted during a
request are outside its accounting. Check the API usage dashboard too. Concurrent CLI runs have
separate budgets; run one at a time. OpenAI budget alerts are separate from this control.

## 8. Reports and cache

Each execution writes under `eval/ragas_runs/<timestamp>_<id>/`:

- `samples.json`: the selected inputs, including metadata, for reproducibility.
- `report.json`: per-record scores, cache hits, per-request token usage/costs, aggregate means,
  number scored for each metric, and completion/error status.

The aggregate mean is only over scored records. Always inspect `status` and `scored`; a partial
run must not be compared as if it were complete. Status is `complete`, `stopped_budget`, or `error`.
Exit code is 0 for complete and 1 for an interrupted evaluation. Schema/configuration errors
fail before any paid requests. Provider exception bodies are omitted to avoid saving sensitive
text; error type remains available.

Completed record scores are cached in `eval/ragas_runs/cache.json`. The key hashes the question,
answer, contexts, reference, scoring version, model, and output limit. Changing any of those
invalidates the cached score. A repeated identical record needs no new judge call. Partially
scored records are not cached and can cost money again when retried. This cache deliberately
reuses a judgment; it does not measure judge variability. To obtain fresh judgments, choose a
new `--output-root`. Cache/report files are local artifacts ignored by Git. They include source
content: keep them private if evaluating sensitive data.

## 9. Capture real pipeline answers

`ClinicalGraphRAGCopilot.ask()` now accepts `capture_evaluation=True`. It returns an
`evaluation_sample` containing the original question, raw answer, and the exact formatted
evidence block used by the prompt builder (graph records, selected dossier text, literature,
and retrieval warnings). This avoids mistakenly scoring against a later retrieval run.
Capture is off by default.

Example export code, to run only when you intend to query the real pipeline:

```python
import json
from pathlib import Path
from clinical_trial_rag_copilot.agent.copilot import ClinicalGraphRAGCopilot

copilot = ClinicalGraphRAGCopilot()  # Uses existing database/generator configuration.
answer = copilot.ask("YOUR REVIEWED QUESTION", capture_evaluation=True)
row = {
    **answer.evaluation_sample,
    "id": "reviewed-case-001",
    "reference": "YOUR INDEPENDENTLY REVIEWED REFERENCE ANSWER",
    "review_status": "Record who reviewed this and against which source snapshot",
}
path = Path("eval/generated/ragas_samples.jsonl")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
```

Use a unique ID for every appended record. Generation/database costs are separate from the
Ragas budget. This example scores the raw synthesis; UI-added guardrail banners and citation-link
rewrites are excluded. Their correctness remains the responsibility of existing guardrail/API tests.

## 10. Testing and next learning exercise

```bash
uv run --extra eval python -m pytest -q tests/test_ragas_eval.py tests/test_api.py
```

Tests use the real Ragas decomposition and scoring code with a mocked OpenAI transport, so they
exercise metric integration without spending credit. They also check rejection before network
calls, failed-request reservations, actual-usage settlement, truncation, schema validation,
cache reuse/invalidation, and partial reports. These are software tests, not evidence of judge
accuracy. A live smoke test is still required to establish provider/model compatibility.

Start by inspecting the two fictional records and predicting which answer should score better.
Then run the small smoke test, inspect the per-record scores and call counts, and compare with
your prediction. Only then build a source-reviewed clinical pilot.

References:
- Ragas RAG evaluation: https://docs.ragas.io/en/latest/getstarted/rag_eval/
- Faithfulness: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/
- Factual correctness: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/

## 11. Reproduce the real-answer pilot

The five references in `eval/cases/ragas_pilot_references.jsonl` were written before
generation and checked against exact excerpts in the November 16 local snapshot. They
are assistant-reviewed lookup labels, not clinician-reviewed or a representative benchmark.
The capture script verifies the quotes, records the snapshot hash, uses the existing
retrieval/prompt/guardrail pipeline at top_k=3, and explicitly uses GPT-5.4 mini for
generation. The judge uses the same model, so shared-model bias is a limitation.

```bash
uv run --extra eval python -m clinical_trial_rag_copilot.eval.ragas_pilot \
  --snapshot eval/pipeline_runs/20261116T070337Z/datasets/oncology_trials.json \
  --output eval/generated/ragas_clinical_pilot_v2
```

Without `--execute`, this validates the reference quotes without retrieval or generation.
Adding `--execute` enables retrieval and up to $0.25 of locally budgeted generation.
A new output directory is required unless `--resume` is explicitly supplied. Resumption
preserves the cost ledger, skips completed examples, and reuses saved generated responses
when the exact prompt matches. A maximum of six generation attempts permits one recovery
while retaining the same overall dollar allowance.

Score captured samples with complete evidence:

```bash
uv run --extra eval python -m clinical_trial_rag_copilot.eval.ragas_eval \
  --samples eval/generated/ragas_clinical_pilot_v1/samples.jsonl \
  --limit 5 --budget-usd 1 --max-calls 60 \
  --max-input-tokens 100000 --max-output-tokens 4096 --execute
```

The first capture exposed an online guardrail bug: trial result consumption was outside
the citation loop, paper and interaction queries ran after session closure, and a return
variable was undefined. These were repaired and covered by connected-session regression
tests. Query failures now yield a warning without falsely claiming trial verification.
Two captured cases still encountered transient Neo4j routing errors; their warning statuses
are preserved. Ragas evaluates raw generated text separately from that guardrail status.

## 12. Results after retrieval and answer-scope improvements

See [the follow-up comparison](ragas_pilot_comparison.md) for the five-case rerun,
including the comparator metric disagreement and its logged diagnosis. The live prompt
now produces focused answers for narrow questions, and explicit NCT IDs receive direct
source lookup. The earlier baseline findings describe the pre-change behavior.
