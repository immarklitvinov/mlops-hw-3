"""Who is calling. Built by trusted code from a token, never from model or request arguments."""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]
