# Release gate: PASS

- candidate run: `baseline_gate_sim_20261212T112448Z` (llm=sim, release=rel-c832ab5701, config=baseline-0.5.0)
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
