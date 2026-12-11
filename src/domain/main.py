"""NimbusDesk domain HTTP service: accounts, service statuses, tickets."""
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, Response
from sqlalchemy import Engine, text

from common.db import make_engine
from common.faults import DOMAIN_FAULTS, Faults
from common.settings import Settings
from domain.auth import current_identity
from domain.faults_mw import FaultMiddleware
from domain.schemas import AccountOut, Identity, StatusOut, TicketIn, TicketOut
from domain.tickets import IdempotencyConflict, UnknownService, create_ticket, get_visible_ticket

Me = Annotated[Identity, Depends(current_identity)]


def create_app(settings: Settings, engine: Engine) -> FastAPI:
    app = FastAPI(title="NimbusDesk domain service", version="1")
    app.state.engine = engine
    app.state.tokens = settings.tokens  # snapshot at start: token -> user_id
    app.state.faults_enabled = settings.faults_enabled
    app.state.faults = faults = Faults(DOMAIN_FAULTS)
    if settings.faults_enabled:  # controlled fault injection: test stands only, never by default
        app.add_middleware(FaultMiddleware, faults=faults)

        @app.get("/_faults")
        def faults_state() -> dict:
            return faults.state()

        @app.post("/_faults/{name}")
        def arm_fault(name: str, count: int = 1) -> dict:
            try:
                faults.arm(name, count)
            except KeyError:
                raise HTTPException(404, detail=f"unknown fault; known: {sorted(DOMAIN_FAULTS)}") from None
            return faults.state()

        @app.delete("/_faults")
        def reset_faults() -> dict:
            faults.reset()
            return faults.state()

    @app.get("/health")
    def health(response: Response) -> dict:
        try:
            with engine.connect() as c:
                c.execute(text("SELECT 1"))
        except Exception as exc:  # noqa: BLE001 - report any DB failure
            response.status_code = 503
            return {"status": "fail", "db": type(exc).__name__}
        return {"status": "ok", "db": "ok"}

    @app.get("/v1/me")
    def whoami(me: Me) -> dict:
        """Identity behind the token. The app uses it to filter documents by tenant and role."""
        return {"user_id": me.user_id, "tenant_id": me.tenant_id, "role": me.role}

    @app.get("/v1/account", response_model=AccountOut)
    def account(me: Me) -> dict:
        with engine.connect() as c:
            row = c.execute(
                text("SELECT * FROM domain.accounts WHERE tenant_id = :t"), {"t": me.tenant_id}
            ).mappings().one()
        return dict(row)

    @app.get("/v1/services")
    def services(me: Me) -> list[dict]:
        """Known service ids and their regions: the agent validates service_id against this list."""
        with engine.connect() as c:
            rows = c.execute(text(
                "SELECT service_id, array_agg(region ORDER BY region) AS regions "
                "FROM domain.service_statuses GROUP BY service_id ORDER BY service_id"
            )).all()
        return [{"service_id": r.service_id, "regions": list(r.regions)} for r in rows]

    @app.get("/v1/services/{service_id}/status", response_model=StatusOut)
    def service_status(
        me: Me,
        service_id: Annotated[str, Path(pattern=r"^[a-z][a-z0-9_]{0,31}$")],
        region: Annotated[str | None, Query(pattern=r"^[a-z]{2,8}$")] = None,
    ) -> dict:
        with engine.connect() as c:
            if region is None:
                region = c.execute(
                    text("SELECT region FROM domain.accounts WHERE tenant_id = :t"), {"t": me.tenant_id}
                ).scalar_one()
            row = c.execute(
                text("SELECT * FROM domain.service_statuses WHERE service_id = :s AND region = :r"),
                {"s": service_id, "r": region},
            ).mappings().one_or_none()
        if row is None:
            raise HTTPException(404, detail=f"unknown service {service_id!r} in region {region!r}")
        return dict(row)

    @app.get("/v1/tickets/{ticket_id}", response_model=TicketOut)
    def read_ticket(me: Me, ticket_id: Annotated[str, Path(max_length=32)]) -> dict:
        ticket = get_visible_ticket(engine, me, ticket_id)
        if ticket is None:
            raise HTTPException(404, detail="ticket not found")
        return ticket

    @app.post("/v1/tickets", response_model=TicketOut, status_code=201)
    def new_ticket(
        me: Me,
        body: TicketIn,
        response: Response,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> dict:
        if not idempotency_key or len(idempotency_key) > 200:
            raise HTTPException(400, detail="Idempotency-Key header (1..200 chars) is required")
        try:
            created, ticket = create_ticket(engine, me, body, idempotency_key)
        except UnknownService:
            raise HTTPException(422, detail=f"unknown service_id {body.service_id!r}") from None
        except IdempotencyConflict:
            raise HTTPException(409, detail="Idempotency-Key already used with a different request") from None
        if not created:
            response.status_code = 200
        return ticket

    return app


def _from_env() -> FastAPI:
    settings = Settings()
    if settings.domain_database_url is None:
        raise RuntimeError("DOMAIN_DATABASE_URL is not set")
    return create_app(settings, make_engine(settings.domain_database_url.get_secret_value()))


def __getattr__(name: str):
    # `uvicorn domain.main:app` builds the app lazily, so importing this module in tests needs no env.
    if name == "app":
        return _from_env()
    raise AttributeError(name)

