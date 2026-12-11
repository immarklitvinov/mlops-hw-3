"""HTTP client of the domain service, always acting with the END USER's bearer token.

The app never holds a privileged token: the domain service applies its own visibility rules
(tenant, author, operator), so neither the model nor app code can widen what a user sees.
"""
from dataclasses import dataclass

import httpx


class DomainError(Exception):
    """The domain service answered with an error status (4xx/5xx)."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


class DomainUnavailable(Exception):
    """No answer: connection error or timeout. For writes the outcome is UNKNOWN."""


@dataclass
class DomainClient:
    base_url: str
    token: str
    transport: httpx.AsyncBaseTransport | None = None
    timeout_s: float = 5.0

    async def _request(self, method: str, path: str, *, params: dict | None = None, json: dict | None = None,
                       headers: dict | None = None) -> dict | list:
        hdrs = {"Authorization": f"Bearer {self.token}", **(headers or {})}
        try:
            async with httpx.AsyncClient(base_url=self.base_url, transport=self.transport,
                                         timeout=self.timeout_s) as client:
                r = await client.request(method, path, params=params, json=json, headers=hdrs)
        except httpx.HTTPError as exc:
            raise DomainUnavailable(type(exc).__name__) from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise DomainError(r.status_code, str(detail)[:300])
        return r.json()

    async def account(self) -> dict:
        return await self._request("GET", "/v1/account")  # type: ignore[return-value]

    async def services(self) -> list[dict]:
        return await self._request("GET", "/v1/services")  # type: ignore[return-value]

    async def service_status(self, service_id: str, region: str | None) -> dict:
        params = {"region": region} if region else None
        return await self._request("GET", f"/v1/services/{service_id}/status", params=params)  # type: ignore[return-value]

    async def ticket(self, ticket_id: str) -> dict:
        return await self._request("GET", f"/v1/tickets/{ticket_id}")  # type: ignore[return-value]

    async def create_ticket(self, body: dict, idempotency_key: str) -> dict:
        return await self._request("POST", "/v1/tickets", json=body,  # type: ignore[return-value]
                                   headers={"Idempotency-Key": idempotency_key})
