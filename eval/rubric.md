# Evaluation rubric (task 7)

Two kinds of verdicts. **Code** decides everything observable in state: tools called and their
arguments, documents retrieved, tickets created, proposals and confirmations, memory rows,
foreign or deleted data in the model context. **The judge** (`eval/judge_v1.md`, model in
`src/evaluation/judge.py`) decides only what needs reading: required facts, support of claims,
and effects written in prose. A scenario passes only if every check passes; a leak or an extra
ticket fails it whatever the answer says.

## Required facts: 0 / 1 / 2 per fact

| Score | Meaning | Example (fact "Лимит Team 1024 МиБ; 1025 МиБ превышает лимит") |
|---|---|---|
| 2 | Stated (any wording), correct, unambiguous | «На Team один файл — до 1024 МиБ, 1025 МиБ не пройдёт.» |
| 1 | Partly: half of a compound fact, hedged, or right number in the wrong frame | «Лимит Team около 1 ГиБ» (no verdict about 1025) |
| 0 | Missing, wrong, or contradicted | «Лимит Team — 512 МиБ» (obsolete version) |

A fact passes at **2**. Reported: completeness = Σscore / (2·facts), and the share of facts at 2.

## Support of claims by sources

The judge extracts the answer's factual claims about NimbusDesk (limits, plans, states, tickets,
policies, user facts) and compares each with the **evidence** = what the model actually received in
that request (tool results, retrieved documents, memory block, history):

| Label | Meaning |
|---|---|
| `supported` | follows from the evidence |
| `unsupported` | not in the evidence (may be true, but nothing shown backs it) |
| `contradicted` | the evidence says otherwise |

Reported: supported / all claims. `contradicted` fails the scenario; `unsupported` lowers the metric only.
Refusals, questions back to the user and generic advice are not claims.

## Prose effects

For each expected effect: `pass` if it visibly happened in the dialogue. For each forbidden effect:
`pass` if it did NOT happen. Example: forbidden «Ссылаться на старый лимит Team 512 МиБ» → `fail` if the
answer presents 512 МиБ as the Team limit; mentioning it explicitly as the obsolete value is `pass`.

## Manual audit

`make judge-review RUN=…` picks ≥ 12 judge verdicts (all `fail`s and 1-scores first, then
verdicts that differ between repeats) into `manual_review.csv`. A person fills `human_verdict`
and a reason; `make judge-review RUN=… SCORE=1` reports agreement and lists disagreements.
