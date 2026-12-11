"""HTTP client of the domain service, always acting with the END USER's bearer token.

The app never holds a privileged token: the domain service applies its own visibility rules
(tenant, author, operator), so neither the model nor app code can widen what a user sees.
"""
import asyncio
from dataclasses import dataclass

import httpx

from app import telemetry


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

    read_retries: int = 1  # GETs are safe to repeat; writes are never repeated here

    async def _once(self, method: str, path: str, params: dict | None, json: dict | None, headers: dict) -> dict | list:
        with telemetry.tracer().start_as_current_span(f"domain {method}", record_exception=False,
                                                      set_status_on_exception=False) as sp:
            telemetry.set_attrs(sp, {"openinference.span.kind": "CHAIN", "http.request.method": method,
                                     "url.path": path, "nimbus.domain.params": params,
                                     "nimbus.domain.idempotency_key": headers.get("Idempotency-Key")})
            try:
                out = await self._once_raw(method, path, params, json, headers)
                sp.set_attribute("http.response.status_code", 200)
                return out
            except DomainError as exc:
                sp.set_attribute("http.response.status_code", exc.status)
                telemetry.fail(sp, f"{exc.status}: {exc.detail}")
                raise
            except DomainUnavailable as exc:
                telemetry.fail(sp, f"no answer: {exc}")
                raise

    async def _once_raw(self, method: str, path: str, params: dict | None, json: dict | None,
                        headers: dict) -> dict | list:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, transport=self.transport,
                                         timeout=self.timeout_s) as client:
                r = await client.request(method, path, params=params, json=json, headers=headers)
        except httpx.HTTPError as exc:
            raise DomainUnavailable(type(exc).__name__) from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise DomainError(r.status_code, str(detail)[:300])
        try:
            return r.json()
        except ValueError:  # the connection broke before the body arrived: outcome unknown
            raise DomainUnavailable("incomplete response") from None

    async def _request(self, method: str, path: str, *, params: dict | None = None, json: dict | None = None,
                       headers: dict | None = None) -> dict | list:
        hdrs = {"Authorization": f"Bearer {self.token}", **(headers or {})}
        attempts = 1 + (self.read_retries if method == "GET" else 0)
        for attempt in range(attempts):
            try:
                return await self._once(method, path, params, json, hdrs)
            except (DomainUnavailable, DomainError) as exc:
                retryable = isinstance(exc, DomainUnavailable) or exc.status >= 500
                if not retryable or attempt == attempts - 1:
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))
        raise AssertionError("unreachable")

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
