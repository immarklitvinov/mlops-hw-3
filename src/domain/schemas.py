"""Request/response models of the NimbusDesk domain service."""
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Identity:
    """Who is calling. Built only from the bearer token, never from request data."""

    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]


class AccountOut(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: float
    storage_limit_gib: float


class StatusOut(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3", "P4"]


class TicketOut(BaseModel):
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str
