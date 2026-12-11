"""Resolve the caller's identity by asking the domain service who owns the bearer token.

The app never decides tenant or role itself and never trusts them from a request body.
"""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
from fastapi import HTTPException, Request

from common.identity import Identity

Resolver = Callable[[str], Awaitable[Identity]]


def domain_resolver(base_url: str, transport: httpx.AsyncBaseTransport | None = None) -> Resolver:
    async def resolve(token: str) -> Identity:
        try:
            async with httpx.AsyncClient(timeout=3, transport=transport) as client:
                r = await client.get(f"{base_url}/v1/me", headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError:
            raise HTTPException(503, detail="identity service unavailable") from None
        if r.status_code == 401:
            raise HTTPException(401, detail="invalid or missing token", headers={"WWW-Authenticate": "Bearer"})
        if r.status_code != 200:
            raise HTTPException(503, detail=f"identity service returned {r.status_code}")
        data = r.json()
        return Identity(user_id=data["user_id"], tenant_id=data["tenant_id"], role=data["role"])

    return resolve


@dataclass(frozen=True)
class Caller:
    """Who is calling and with which token: the token is forwarded to the domain service as-is."""
    identity: Identity
    token: str


def _bearer(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token or token != token.strip():
        raise HTTPException(401, detail="invalid or missing token", headers={"WWW-Authenticate": "Bearer"})
    return token


async def current_identity(request: Request) -> Identity:
    return await request.app.state.resolve_identity(_bearer(request))


async def current_caller(request: Request) -> Caller:
    token = _bearer(request)
    return Caller(await request.app.state.resolve_identity(token), token)
