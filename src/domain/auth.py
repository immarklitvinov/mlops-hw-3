"""Bearer token -> Identity. The token is opaque: a key into a server-side table."""
from fastapi import HTTPException, Request
from sqlalchemy import text

from domain.schemas import Identity

_UNAUTHORIZED = HTTPException(status_code=401, detail="invalid or missing token",
                              headers={"WWW-Authenticate": "Bearer"})


def current_identity(request: Request) -> Identity:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token or token != token.strip():
        raise _UNAUTHORIZED
    user_id = request.app.state.tokens.get(token)
    if user_id is None:
        raise _UNAUTHORIZED
    with request.app.state.engine.connect() as c:
        row = c.execute(
            text("SELECT user_id, tenant_id, role FROM domain.identities WHERE user_id = :u"),
            {"u": user_id},
        ).one_or_none()
    if row is None:  # token configured, identity not seeded yet
        raise _UNAUTHORIZED
    return Identity(user_id=row.user_id, tenant_id=row.tenant_id, role=row.role)
