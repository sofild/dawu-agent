r"""Dedicated web entry point for Dawu Agent.

Starts the FastAPI backend, serves frontend static assets, and exposes
report downloads under a single process.

Usage:
    .venv\Scripts\python.exe web_entry.py
    # or with custom port:
    .venv\Scripts\python.exe web_entry.py --port 8080
"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response

from dawu_agent.config.loader import ConfigLoader
from dawu_agent.server.app import create_app

# No build chain: make browsers revalidate with ETag/Last-Modified on every
# load, otherwise a stale cached api.js/app.js can silently mask UI updates.
_NO_CACHE = {"Cache-Control": "no-cache"}


class _NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def main() -> None:
    parser = argparse.ArgumentParser(description="Dawu Agent Web UI")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    args = parser.parse_args()

    settings = ConfigLoader("config").load()
    app = create_app(settings)

    web_dir = Path(__file__).parent / "web"
    if not web_dir.exists():
        raise RuntimeError(f"Frontend directory not found: {web_dir}")

    # Explicit page routes must be registered before the catch-all static mount.
    @app.get("/")
    async def root() -> FileResponse:
        return FileResponse(web_dir / "index.html", headers=_NO_CACHE)

    @app.get("/app")
    async def app_page() -> FileResponse:
        return FileResponse(web_dir / "index.html", headers=_NO_CACHE)

    @app.get("/chat")
    async def chat_page() -> FileResponse:
        return FileResponse(web_dir / "index.html", headers=_NO_CACHE)

    @app.get("/login")
    async def login_page() -> FileResponse:
        return FileResponse(web_dir / "login.html", headers=_NO_CACHE)

    app.mount("/", _NoCacheStaticFiles(directory=web_dir), name="static")

    print(f"Starting Dawu Agent Web UI on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
