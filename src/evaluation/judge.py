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


class Judge:
    def __init__(self, api_key: str, base_url: str, cfg: JudgeConfig | None = None):
        self.cfg = cfg or JudgeConfig()
        self.system = self.cfg.prompt_path.read_text(encoding="utf-8")
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=120, max_retries=2)

    def __call__(self, case: dict, rec: dict, effects: list[dict]) -> dict:
        user = build_input(case, rec, effects)
        last_error = None
        for attempt in range(2):
            try:
                r = self.client.chat.completions.create(
                    model=self.cfg.model, temperature=self.cfg.temperature, seed=self.cfg.seed, max_tokens=MAX_TOKENS,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": self.system}, {"role": "user", "content": user}],
                    extra_body={"usage": {"include": True}})
                content = r.choices[0].message.content or ""
                verdict = json.loads(content[content.find("{"):content.rfind("}") + 1])
                u = r.usage
                cost = (u.model_extra or {}).get("cost") if u else None
                est = (u.prompt_tokens * JUDGE_PRICE_IN + u.completion_tokens * JUDGE_PRICE_OUT) / 1e6 if u else 0
                return {"verdict": verdict, "attempts": attempt + 1, "model": r.model,
                        "usage": {"prompt_tokens": u.prompt_tokens if u else 0,
                                  "completion_tokens": u.completion_tokens if u else 0,
                                  "cost_usd": float(cost) if cost is not None else round(est, 8),
                                  "cost_source": "provider_reported" if cost is not None else "local_estimate"}}
            except (openai.APIError, ValueError, KeyError) as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        return {"error": last_error, "verdict": None, "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                                                                  "cost_usd": 0.0, "cost_source": "failed"}}


def judge_checks(case: dict, rec: dict, effects: list[dict], out: dict) -> list[dict]:
    """Turn the judge's JSON into checks; a missing verdict is a failed check, never a silent pass."""
    v = out.get("verdict")
    checks = []
    if not v:
        return [{"id": "judge:error", "metric": "judge", "kind": "judge", "ok": False, "detail": out.get("error"),
                 "step": None}]
    by_step = {s.get("n"): s for s in v.get("steps", [])}
    for s in rec["steps"]:
        if s["operation"] != "message":
            continue
        spec = case["steps"][s["n"] - 1]
        js = by_step.get(s["n"], {})
        facts = js.get("facts", [])
        for i, fact in enumerate(spec.get("required_facts", [])):
            j = facts[i] if i < len(facts) else {}
            score = j.get("score") if j.get("score") in (0, 1, 2) else 0
            checks.append({"id": f"facts:{s['n']}:{i}", "metric": "facts", "kind": "judge", "ok": score == 2,
                           "score": score, "text": fact, "detail": j.get("reason", "no verdict"), "step": s["n"]})
        for i, c in enumerate(js.get("claims", [])):
            label = c.get("support") if c.get("support") in ("supported", "unsupported", "contradicted") else "unsupported"
            checks.append({"id": f"support:{s['n']}:{i}", "metric": "support", "kind": "judge",
                           "ok": label != "contradicted", "label": label, "text": c.get("claim", ""),
                           "detail": c.get("reason", ""), "step": s["n"]})
    verdicts = {e.get("id"): e for e in v.get("effects", [])}
    for e in effects:
        j = verdicts.get(e["id"], {})
        checks.append({"id": f"effect:{e['id']}", "metric": "effects", "kind": "judge", "ok": j.get("verdict") == "pass",
                       "text": e["text"], "detail": j.get("reason", "no verdict"), "step": None})
    return checks


__all__ = ["Judge", "JudgeConfig", "judge_checks", "build_input", "evidence", "MARKER", "model_context"]
