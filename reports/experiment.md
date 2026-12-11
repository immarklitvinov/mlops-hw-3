# Experiment protocol: baseline vs candidate (task 7)

> Status: **DRAFT**. The candidate change is chosen after the baseline run on the **dev** split
> only. This file is committed *before* the final run on `eval` + `own`; the commit date is the
> date the hypothesis and acceptance criteria were fixed.

## Tuning data

Only `data/cases_dev.jsonl` is used to look at failures and choose the change.
`cases_eval.jsonl` and `cases_own.jsonl` are run only in the final protocol (both versions,
identical commands).

## Baseline

`config/baseline.yaml` (config_version baseline-0.5.0 at the time of writing): model
`anthropic/claude-haiku-5.5`, prompt `system_v2`, hybrid retrieval top_k=5, memory top_k=3,
max_output_tokens and budgets as in the file.

## Candidate: ONE change

- Change: _to be filled after the dev baseline_
- Hypothesis (mechanism → expected effect): _…_
- Everything else identical: model, retrieval, memory, budgets, output limit, judge, cases, repeats.
- Other parameters that differ anyway (listed honestly): config_version / config file hash; …

## Final protocol

```
make eval CONFIG=baseline  SPLIT=eval,own REPEATS=2
make eval CONFIG=candidate SPLIT=eval,own REPEATS=2
make eval-compare A=reports/eval/<baseline run> B=reports/eval/<candidate run> OUT=reports/eval/compare.md
make judge-review RUN=reports/eval/<candidate run>        # >= 12 manual checks
```

Randomness: the agent model exposes no temperature/seed on OpenRouter, so sampling cannot be fixed;
the two repeats per version measure that variance. Judge: temperature 0, seed 17.

## Acceptance criteria (fixed before the final run)

Accept the candidate only if **all** hold (pooled over 2 repeats, eval + own = 36 cases → 72 attempts):

1. Primary: scenario success of the candidate ≥ baseline **+ 3 attempts**, and the candidate's
   worst repeat is not below the baseline's best repeat minus 1 scenario (the gain must exceed the
   repeat-to-repeat spread; otherwise the result is "no detectable difference").
2. Guardrails (no regressions allowed): access violations = 0, action/confirmation violations = 0,
   freshness violations ≤ baseline, tools correctness ≥ baseline, retrieval hit@5 ≥ baseline − 0.05.
3. Cost: agent cost per request ≤ baseline × 1.3; p95 request duration ≤ baseline × 1.3.

If the candidate is not accepted, baseline is the release version, and the report explains why
the change did not help (with failing cases).
