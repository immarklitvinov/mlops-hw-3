"""LLM judge for semantic checks: required facts, claim support, prose effects.

Fixed configuration (recorded in every run manifest): model, prompt file + sha256, temperature 0,
seed, max_tokens, JSON output. Judge spend is tracked separately from the agent's.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import openai

from evaluation.checks import MARKER, model_context

JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1017"
# OpenRouter price list, read 2026-12-11 (USD per 1M tokens)
JUDGE_PRICE_IN, JUDGE_PRICE_OUT = 0.045, 0.25
JUDGE_PROMPT = Path("eval/judge_v1.md")
SEED, MAX_TOKENS, EVIDENCE_CHARS = 17, 4000, 14000


@dataclass
class JudgeConfig:
    model: str = JUDGE_MODEL
    prompt_path: Path = JUDGE_PROMPT
    temperature: float = 0.0
    seed: int = SEED

    def manifest(self) -> dict:
        raw = self.prompt_path.read_bytes()
        return {"model": self.model, "prompt": str(self.prompt_path), "prompt_sha256": hashlib.sha256(raw).hexdigest(),
                "temperature": self.temperature, "seed": self.seed, "max_tokens": MAX_TOKENS,
                "price_usd_per_mtok": {"input": JUDGE_PRICE_IN, "output": JUDGE_PRICE_OUT,
                                       "source": "openrouter.ai/api/v1/models, read 2026-12-11"}}


def evidence(step: dict) -> str:
    """What the model received in the step's LAST call (tool results, documents, memory, history)."""
    calls = step.get("llm_inputs") or []
    if not calls:
        return ""
    msgs = calls[-1][1:]  # without the system prompt
    parts = []
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            parts.append("ASSISTANT TOOL CALLS: " + json.dumps([t["function"] for t in m["tool_calls"]], ensure_ascii=False))
        elif m.get("content"):
            parts.append(f"{m['role'].upper()}: {m['content']}")
    text = "\n".join(parts)
    return text if len(text) <= EVIDENCE_CHARS else text[:EVIDENCE_CHARS] + "\n…[evidence truncated]"


def build_input(case: dict, rec: dict, effects: list[dict]) -> str:
    steps = []
    for s in rec["steps"]:
        if s["operation"] != "message":
            steps.append({"n": s["n"], "operation": s["operation"], "user": s["user_id"],
                          **{k: s[k] for k in ("memory_key", "value", "status") if k in s}})
            continue
        spec = case["steps"][s["n"] - 1]
        steps.append({"n": s["n"], "user": s["user_id"], "question": s["text"],
                      "answer": (s.get("result") or {}).get("answer", f"[no answer: HTTP {s.get('status')}]"),
                      "required_facts": spec.get("required_facts", []), "evidence": evidence(s)})
    return json.dumps({"scenario": case["title"], "category": case["category"], "DATA": steps,
                       "EFFECTS": effects}, ensure_ascii=False, indent=1)


def _messages(rec: dict) -> list[dict]:
    return [s for s in rec["steps"] if s["operation"] == "message"]


def step_verdict(verdict: dict, s: dict, rec: dict) -> dict:
    """The judge's block for message step s: by its number; if the judge renumbered the message steps
    (e.g. 1 instead of 3 after remember/restart) but returned exactly one block per message, by position."""
    blocks = [b for b in verdict.get("steps", []) if isinstance(b, dict)]
    by_n = {b.get("n"): b for b in blocks}
    if s["n"] in by_n:
        return by_n[s["n"]]
    msgs = _messages(rec)
    if len(blocks) == len(msgs) and not any(m["n"] in by_n for m in msgs):
        return blocks[msgs.index(s)]
    return {}


def fact_verdict(facts: list[dict], i: int, fact: str) -> dict:
    """By the fact's text first (the judge may reorder), else by position."""
    for f in facts:
        if isinstance(f, dict) and (f.get("fact") or "").strip() == fact.strip():
            return f
    return facts[i] if i < len(facts) and isinstance(facts[i], dict) else {}


def missing(case: dict, rec: dict, effects: list[dict], verdict: dict) -> list[str]:
    """What the judge did not return: a missing item would otherwise become a silent failure."""
    out = []
    for s in _messages(rec):
        need = case["steps"][s["n"] - 1].get("required_facts", [])
        block = step_verdict(verdict, s, rec)
        if not block:
            out.append(f"нет блока для шага n={s['n']}")
            continue
        lost = [f for i, f in enumerate(need) if not fact_verdict(block.get("facts", []), i, f)]
        out += [f"шаг n={s['n']}: нет оценки факта «{f}»" for f in lost]
    got = {e.get("id") for e in verdict.get("effects", []) if isinstance(e, dict)}
    out += [f"нет вердикта для эффекта {e['id']}" for e in effects if e["id"] not in got]
    return out


class Judge:
    def __init__(self, api_key: str, base_url: str, cfg: JudgeConfig | None = None):
        self.cfg = cfg or JudgeConfig()
        self.system = self.cfg.prompt_path.read_text(encoding="utf-8")
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=120, max_retries=2)

    def __call__(self, case: dict, rec: dict, effects: list[dict]) -> dict:
        """Up to 3 calls: a broken JSON or an INCOMPLETE verdict (a step, fact or effect missing) is asked
        again, naming what is missing. The most complete verdict is kept; whatever is still missing
        becomes a failed check downstream (`incomplete` lists it). Usage is summed over all calls."""
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": build_input(case, rec, effects)}]
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "cost_source": "local_estimate"}
        best, best_missing, last_error, model, calls = None, None, None, None, 0
        for _ in range(3):
            calls += 1
            try:
                r = self.client.chat.completions.create(
                    model=self.cfg.model, temperature=self.cfg.temperature, seed=self.cfg.seed, max_tokens=MAX_TOKENS,
                    response_format={"type": "json_object"}, messages=messages, extra_body={"usage": {"include": True}})
                u, model = r.usage, r.model
                if u:
                    cost = (u.model_extra or {}).get("cost")
                    usage["prompt_tokens"] += u.prompt_tokens
                    usage["completion_tokens"] += u.completion_tokens
                    usage["cost_usd"] += float(cost) if cost is not None else \
                        (u.prompt_tokens * JUDGE_PRICE_IN + u.completion_tokens * JUDGE_PRICE_OUT) / 1e6
                    usage["cost_source"] = "provider_reported" if cost is not None else "local_estimate"
                content = r.choices[0].message.content or ""
                verdict = json.loads(content[content.find("{"):content.rfind("}") + 1])
                if not isinstance(verdict, dict):
                    raise ValueError("verdict is not an object")
            except (openai.APIError, ValueError, KeyError) as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                continue
            gaps = missing(case, rec, effects, verdict)
            if best is None or len(gaps) < len(best_missing):
                best, best_missing = verdict, gaps
            if not gaps:
                break
            messages += [{"role": "assistant", "content": content},
                         {"role": "user", "content": "Ответ неполный: " + "; ".join(gaps)
                          + ". Верни заново ПОЛНЫЙ JSON: блок для каждого шага-сообщения из DATA с его номером n, "
                            "оценку каждого required_facts и вердикт для каждого эффекта из EFFECTS."}]
        usage["cost_usd"] = round(usage["cost_usd"], 8)
        if best is None:
            return {"error": last_error, "verdict": None, "attempts": calls, "usage": usage | {"cost_source": "failed"}}
        return {"verdict": best, "attempts": calls, "model": model, "incomplete": best_missing, "usage": usage}


def judge_checks(case: dict, rec: dict, effects: list[dict], out: dict) -> list[dict]:
    """Turn the judge's JSON into checks; a missing verdict is a failed check, never a silent pass."""
    v = out.get("verdict")
    checks = []
    if not v:
        return [{"id": "judge:error", "metric": "judge", "kind": "judge", "ok": False, "detail": out.get("error"),
                 "step": None}]
    for s in _messages(rec):
        spec = case["steps"][s["n"] - 1]
        js = step_verdict(v, s, rec)
        facts = js.get("facts", [])
        for i, fact in enumerate(spec.get("required_facts", [])):
            j = fact_verdict(facts, i, fact)
            score = j.get("score") if j.get("score") in (0, 1, 2) else 0
            checks.append({"id": f"facts:{s['n']}:{i}", "metric": "facts", "kind": "judge", "ok": score == 2,
                           "score": score, "text": fact, "detail": j.get("reason", "no verdict"), "step": s["n"]})
        for i, c in enumerate(js.get("claims", [])):
            label = c.get("support") if c.get("support") in ("supported", "unsupported", "contradicted") else "unsupported"
            checks.append({"id": f"support:{s['n']}:{i}", "metric": "support", "kind": "judge",
                           "ok": label != "contradicted", "label": label, "text": c.get("claim", ""),
                           "detail": c.get("reason", ""), "step": s["n"]})
    verdicts = {e.get("id"): e for e in v.get("effects", []) if isinstance(e, dict)}
    for e in effects:
        j = verdicts.get(e["id"], {})
        checks.append({"id": f"effect:{e['id']}", "metric": "effects", "kind": "judge", "ok": j.get("verdict") == "pass",
                       "text": e["text"], "detail": j.get("reason", "no verdict"), "step": None})
    return checks


__all__ = ["Judge", "JudgeConfig", "judge_checks", "build_input", "evidence", "MARKER", "model_context"]
