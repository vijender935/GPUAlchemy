"""Token checks for the REST endpoints and the MCP gateway."""

import hmac
import os

from fastapi import Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.middleware.base import BaseHTTPMiddleware

endpoint_bearer = HTTPBearer(auto_error=False)
endpoint_auth_dependency = Depends(endpoint_bearer)


def token_matches(provided: str, expected: str) -> bool:
    """Constant-time comparison that also tolerates non-ASCII input."""
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def require_endpoint_auth(
    credentials: HTTPAuthorizationCredentials | None = endpoint_auth_dependency,
) -> None:
    expected = os.getenv("MODAL_ENDPOINT_TOKEN")
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Endpoint authentication is not configured",
        )
    if credentials is None or not token_matches(credentials.credentials, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )


class MCPPathTokenMiddleware(BaseHTTPMiddleware):
    """Authenticate MCP requests using MCP_PATH_TOKEN in URL path (/mcp/<token>) or Bearer header."""

    async def dispatch(self, request: Request, call_next):
        if request.url.path == "/health":
            return JSONResponse({"status": "healthy", "service": "gpualchemy-mcp"})

        expected = os.getenv("MCP_PATH_TOKEN")
        if not expected:
            return JSONResponse(
                {"detail": "MCP_PATH_TOKEN is not configured on Modal"},
                status_code=503,
            )

        path = request.url.path
        if path.startswith("/mcp/"):
            token, _, rest = path[len("/mcp/") :].partition("/")
            if token_matches(token, expected):
                request.scope["path"] = f"/mcp/{rest}" if rest else "/mcp"
                request.scope["raw_path"] = request.scope["path"].encode("utf-8")
                return await call_next(request)

        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer ") and token_matches(auth_header[7:], expected):
            return await call_next(request)

        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
