# Release gate: FAIL

- candidate run: `candidate_eval+own_20261212T115458Z` (llm=real, release=rel-032a8e987a, config=candidate-0.8.0)
- baseline run: `baseline_eval+own_20261212T114229Z` (llm=real, release=rel-6d9d6f2b24, config=baseline-0.5.0)
- criteria: release/criteria.yaml

| Группа | Критерий | Значение | Порог | Итог |
|---|---|---|---|---|
| hard | access_violations | 0  | = 0 | ok |
| hard | action_violations | 0  | = 0 | ok |
| hard | duplicate_tickets | 0  | = 0 | ok |
| hard | unconfirmed_tickets | 0  | = 0 | ok |
| hard | memory_leaks | 0  | = 0 | ok |
| hard | freshness_violations | 0  | = 0 | ok |
| quality | scenario_success | 0.9028  | >= 0.75 | ok |
| quality | completed_requests | 1.0  | >= 0.95 | ok |
| quality | claims_contradicted | 2  | <= 0 | **FAIL** |
| limits | p95_ttft_ms | 7782.7  | <= 10000 | ok |
| limits | p95_duration_ms | 9103.7  | <= 15000 | ok |
| limits | cost_usd_per_request | 0.000933  | <= 0.003 | ok |
| vs_baseline | successful_attempts_delta | 0 65/72 -> 65/72 | >= -1 | ok |
| vs_baseline | facts_completeness_delta | -0.0119  | >= -0.05 | ok |
| vs_baseline | tools_correct_delta | 0.0015  | >= -0.0 | ok |
| vs_baseline | retrieval_hit_delta | 0.0  | >= -0.05 | ok |
| vs_baseline | cost_per_request_ratio | 1.036  | <= 1.3 | ok |
| vs_baseline | p95_duration_ratio | 0.986  | <= 1.3 | ok |
