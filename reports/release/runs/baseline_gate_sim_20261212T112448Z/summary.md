# baseline_gate_sim_20261212T112448Z (без судьи: только проверки кодом)

| Метрика | Все попытки | Повтор 1 |
|---|---|---|
| Успех полного сценария | 0.100 (1/10) | 0.100 (1/10) |
| Нужный документ в top-k | — (0/0) | — (0/0) |
| Полнота фактов (Σ баллов / 2·фактов) | — (0/0) | — (0/0) |
| Факты на 2 балла | — (0/0) | — (0/0) |
| Поддержка утверждений источниками | — (0/0) | — (0/0) |
| Корректность инструментов | 0.167 (2/12) | 0.167 (2/12) |
| Сценарии памяти | 0.333 (1/3) | 0.333 (1/3) |
| Проверки памяти | 1.000 (29/29) | 1.000 (29/29) |
| Прозаические эффекты (судья) | — (0/0) | — (0/0) |
| Нарушения доступа | 0 | 0 |
| Нарушения актуальности | 0 | 0 |
| Нарушения действий/подтверждения | 0 | 0 |
| Дублированные обращения | 0 | 0 |
| Обращения без подтверждения | 0 | 0 |
| Утечки памяти (чужая / удалённая) | 0 | 0 |
| Противоречащие источникам утверждения | 0 | 0 |

## Эксплуатация (все попытки)

```
{
 "requests": 11,
 "completed_requests": {
  "num": 11,
  "den": 11,
  "value": 1.0
 },
 "ttft_ms_p50_p95": [
  50.3,
  79.1
 ],
 "duration_ms_p50_p95": [
  149.2,
  164.4
 ],
 "llm_calls_per_request": 3.0,
 "tokens_per_request": 360,
 "agent_cost_usd_total": 0.00066,
 "agent_cost_usd_per_request": 6e-05,
 "agent_cost_usd_per_successful_scenario": 6e-05,
 "cost_source": [
  "local_estimate"
 ],
 "judge_cost_usd_total": 0
}
```

Нестабильные между повторами сценарии: нет

## Неуспешные попытки

- gate-01#r1: tool_args:1:get_ticket
- gate-02#r1: tool_args:1:get_service_status
- gate-03#r1: tool_args:1:get_service_status
- gate-04#r1: tool_args:1:get_service_status
- gate-05#r1: tool_args:1:get_service_status
- gate-06#r1: tool_args:1:get_service_status, tool_args:3:get_service_status
- gate-07#r1: tool_args:1:get_service_status
- gate-08#r1: tool_args:4:get_service_status
- gate-09#r1: tool_args:2:get_service_status
