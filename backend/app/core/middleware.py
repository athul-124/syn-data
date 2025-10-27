"""Middleware configuration for the SynData FastAPI application."""
from __future__ import annotations

import re
from typing import Iterable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.httpsredirect import HTTPSRedirectMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from config import settings

# Default hosts allowed by the TrustedHost middleware
TRUSTED_HOSTS: Iterable[str] = (
    "localhost",
    "127.0.0.1",
    "*.replit.app",
    "*.repl.co",
)


def configure_middleware(app: FastAPI) -> None:
    """Register global middleware components on the application."""
    _configure_trusted_hosts(app)
    _configure_gzip(app)
    _configure_https_redirect(app)
    _configure_proxy_headers(app)
    _configure_security_headers(app)
    _configure_cors(app)


def _configure_trusted_hosts(app: FastAPI) -> None:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(TRUSTED_HOSTS))


def _configure_gzip(app: FastAPI) -> None:
    app.add_middleware(GZipMiddleware, minimum_size=1000)


def _configure_https_redirect(app: FastAPI) -> None:
    if getattr(settings, "force_https", False):
        app.add_middleware(HTTPSRedirectMiddleware)


def _configure_proxy_headers(app: FastAPI) -> None:
    if getattr(settings, "trust_proxy_headers", True):
        from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

        app.add_middleware(
            ProxyHeadersMiddleware,
            trusted_hosts=getattr(settings, "trusted_proxies", []),
        )


def _configure_security_headers(app: FastAPI) -> None:
    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        csp = getattr(
            settings,
            "csp",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none';",
        )
        response.headers["Content-Security-Policy"] = csp

        if getattr(settings, "force_https", False) or request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains; preload"
            )

        return response


def _configure_cors(app: FastAPI) -> None:
    static_origins = [
        "http://localhost:3000",
        "http://localhost:5000",
    ]
    replit_regex = r"^https://([a-z0-9-]+\.)*(replit\.app|repl\.co)$"

    app.add_middleware(
        CORSMiddleware,
        allow_origins=static_origins,
        allow_origin_regex=replit_regex,
        allow_credentials=getattr(settings, "cors_allow_credentials", False),
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Requested-With"],
    )
