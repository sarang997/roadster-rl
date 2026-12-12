"""Loopback-only application for the Roadster lab."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .api import create_router

ROOT = Path(__file__).resolve().parents[1]


def create_app(run_dir=None):
    router, service = create_router(Path(run_dir or ROOT / "runs").resolve())

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await asyncio.to_thread(service.close)

    app = FastAPI(
        title="Roadster RL", lifespan=lifespan, docs_url="/api/docs", redoc_url=None
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    app.state.roadster = service
    app.include_router(router)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/roadster", include_in_schema=False)
    def redirect():
        return RedirectResponse("/")

    if (ROOT / "web/dist/index.html").is_file():
        app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True))
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.run_dir), host="127.0.0.1", port=args.port, access_log=False
    )


if __name__ == "__main__":
    main()
