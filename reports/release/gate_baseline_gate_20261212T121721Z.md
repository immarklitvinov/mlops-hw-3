# Release gate: FAIL

- candidate run: `baseline_gate_20261212T121721Z` (llm=real, release=rel-9cb2997727, config=baseline-0.5.0)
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
| quality | scenario_success | 0.8  | >= 0.75 | ok |
| quality | completed_requests | 1.0  | >= 0.95 | ok |
| quality | claims_contradicted | 2  | <= 0 | **FAIL** |
| limits | p95_ttft_ms | 12008.6  | <= 10000 | **FAIL** |
| limits | p95_duration_ms | 13475.1  | <= 15000 | ok |
| limits | cost_usd_per_request | 0.001286  | <= 0.003 | ok |
