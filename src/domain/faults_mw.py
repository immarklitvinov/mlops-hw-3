"""ASGI middleware that injects domain faults (FAULTS_ENABLED only).

tool_http_error           GET /v1/account, /v1/services*, /v1/tickets/* -> 503 (a broken dependency)
lost_write_response_once  POST /v1/tickets runs normally (the ticket IS committed), the response
                          headers go out, the body never does, and the connection is dropped.
                          The client sees a broken response and cannot know whether it was created.
"""
from common.faults import Faults

_READS = ("/v1/account", "/v1/services", "/v1/tickets/")


class FaultMiddleware:
    def __init__(self, app, faults: Faults):
        self.app, self.faults = app, faults

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        method, path = scope["method"], scope["path"]
        if method == "GET" and path.startswith(_READS) and self.faults.take("tool_http_error"):
            await send({"type": "http.response.start", "status": 503,
                        "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"detail": "injected fault: tool_http_error"}'})
            return None
        if method == "POST" and path == "/v1/tickets" and self.faults.take("lost_write_response_once"):
            async def headers_only(message):
                if message["type"] == "http.response.start":
                    await send(message)

            await self.app(scope, receive, headers_only)  # the ticket is created and committed here
            raise ConnectionAbortedError("injected fault: connection closed before the response body")
        return await self.app(scope, receive, send)
