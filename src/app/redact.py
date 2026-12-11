"""De-identification of text that goes into traces.

Traces keep a readable snapshot of what the model saw (a hash alone does not explain a wrong
answer), so instead of hashing we mask what must never be stored: access tokens, API keys,
e-mails, phone and card numbers, plus any exact secret value the process knows about.
Business identifiers (T101, NOTE-731, 429, document ids) are kept on purpose.
"""
import re

PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer <token>"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "<api-key>"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "<jwt>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "<card-number>"),
    # +7 915 123-45-67 / 8 (915) 123 45 67; dates and ids like 2026-12-11 or T101 are left alone
    (re.compile(r"(?<![\w-])(?:\+\d{1,3}|8)[ (-]*\d{3}[ )-]*\d{3}[ -]*\d{2}[ -]*\d{2}(?![\d-])"), "<phone>"),
]


class Redactor:
    def __init__(self, secrets: list[str] | None = None, max_chars: int = 4000):
        # longest first, so a secret that contains another one is masked whole
        self.secrets = sorted({s for s in (secrets or []) if s and len(s) >= 6}, key=len, reverse=True)
        self.max_chars = max_chars

    def __call__(self, value: object, limit: int | None = None) -> str:
        s = value if isinstance(value, str) else str(value)
        for secret in self.secrets:
            s = s.replace(secret, "<secret>")
        for pattern, repl in PATTERNS:
            s = pattern.sub(repl, s)
        limit = limit or self.max_chars
        return s if len(s) <= limit else s[:limit] + f"…[+{len(s) - limit} chars]"
