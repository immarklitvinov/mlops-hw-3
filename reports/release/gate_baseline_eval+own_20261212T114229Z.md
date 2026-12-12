# Release gate: FAIL

- candidate run: `baseline_eval+own_20261212T114229Z` (llm=real, release=rel-6d9d6f2b24, config=baseline-0.5.0)
- baseline run: —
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
| quality | claims_contradicted | 1  | <= 0 | **FAIL** |
| limits | p95_ttft_ms | 7581.0  | <= 10000 | ok |
| limits | p95_duration_ms | 9233.9  | <= 15000 | ok |
| limits | cost_usd_per_request | 0.000901  | <= 0.003 | ok |
