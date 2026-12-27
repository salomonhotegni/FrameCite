from fastapi import HTTPException
from starlette.responses import JSONResponse


class BodyLimit:
    """Reject oversized bodies before multipart parsing can spool unbounded uploads."""

    def __init__(self, app, maximum):
        self.app, self.maximum = app, maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        try:
            advertised = int(headers.get(b"content-length", b"0"))
        except ValueError:
            advertised = self.maximum + 1
        if advertised > self.maximum:
            return await JSONResponse(
                {"error": {"code": "file_too_large", "message": "Request exceeds upload limit"}},
                status_code=413,
            )(scope, receive, send)
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.maximum:
                raise HTTPException(413, "Request exceeds upload limit")
            return message

        await self.app(scope, bounded_receive, send)


class SameOriginWrites:
    """Refuse state-changing requests that a browser sent on behalf of another website.

    The app has no login, so without this any page open in the same browser could submit
    uploads to the loopback address and spend the inference budget.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in {"GET", "HEAD", "OPTIONS"}:
            site = dict(scope["headers"]).get(b"sec-fetch-site", b"none")
            if site not in {b"none", b"same-origin"}:
                return await JSONResponse(
                    {"error": {"code": "cross_origin", "message": "Cross-site request refused"}},
                    status_code=403,
                )(scope, receive, send)
        await self.app(scope, receive, send)
