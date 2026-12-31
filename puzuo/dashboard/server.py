"""Serve one trusted Puzuo project, with optional operator and observer tokens."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile, ZIP_STORED

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from ..recipe.discovery import DISCOVERY_GROUPS, discover
from ..recipe.configuration import definition
from ..runs.comparison import compare_runs, report_text
from ..runs.library import annotate
from .jobs import Jobs
from .workspace import Workspace

STATIC = Path(__file__).parent / "static"
LOCAL = {"localhost", "127.0.0.1", "::1"}


def access(token, admin, viewer, read_only):
    if not admin or secrets.compare_digest(token.encode(), admin.encode()):
        return "view" if read_only else "edit"
    if viewer and secrets.compare_digest(token.encode(), viewer.encode()):
        return "view"
    return None


def archive(workspace, value):
    path = workspace.path(value, under="outputs")
    is_export = (path / "decision_config.json").is_file()
    if not is_export and not (
        path.parent.name == "checkpoints"
        and path.name.startswith("step-")
        and (path.parent.parent / "run.yaml").is_file()
    ):
        raise ValueError("select an export or checkpoint to download")
    temporary = TemporaryDirectory()
    target = Path(temporary.name) / "artifact.zip"
    try:
        with ZipFile(target, "w", compression=ZIP_STORED, allowZip64=True) as out:
            for item in path.rglob("*"):
                if item.is_symlink() or not item.resolve().is_relative_to(path):
                    raise ValueError("archive cannot contain symbolic links")
                if item.is_file():
                    out.write(item, item.relative_to(path))
    except BaseException:
        temporary.cleanup()
        raise
    return FileResponse(
        target,
        filename=path.name + ".zip",
        background=BackgroundTask(temporary.cleanup),
    )


def create_app(root, *, token="", viewer="", read_only=False, remote=False):
    if (remote or viewer) and not token:
        raise ValueError(
            "set PUZUO_DASHBOARD_TOKEN to enable remote or multi-user access"
        )
    if viewer and viewer == token:
        raise ValueError("operator and viewer tokens must differ")
    workspace = Workspace(root)
    jobs = Jobs(workspace)
    app = FastAPI(title="Puzuo", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.workspace = workspace
    app.state.jobs = jobs

    protect_routes(app, remote, token, viewer, read_only)
    auth_routes(app, token, viewer, read_only)
    updates(app, workspace, jobs, token)
    editor_routes(app, workspace)
    action_routes(app, workspace, jobs)
    from .labs import routes

    routes(app, workspace, jobs)
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="dashboard")
    return app


def protect_routes(app, remote, token, viewer, read_only):
    @app.middleware("http")
    async def protect(request: Request, call_next):
        origin = request.headers.get("origin")
        host = request.headers.get("host", "")
        if (not remote and request.url.hostname not in LOCAL) or (
            origin and urlsplit(origin).netloc.lower() != host.lower()
        ):
            return JSONResponse({"error": "origin denied"}, 403)
        if request.method != "GET" and request.headers.get("x-puzuo") != "1":
            return JSONResponse({"error": "missing project request header"}, 403)
        if request.url.path.startswith("/api/") and request.url.path != "/api/login":
            secret = request.headers.get("authorization", "").removeprefix(
                "Bearer "
            ) or request.cookies.get("puzuo", "")
            role = access(secret, token, viewer, read_only)
            if not role:
                return JSONResponse({"error": "sign in required"}, 401)
            request.state.role = role
            if (
                role != "edit"
                and request.method != "GET"
                and request.url.path
                not in ("/api/compare", "/api/discover", "/api/draft", "/api/logout")
            ):
                return JSONResponse({"error": "read-only access"}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response


def auth_routes(app, token, viewer, read_only):
    async def invalid(request, exc):
        return JSONResponse({"error": str(exc)}, 400)

    for kind in (ValueError, TypeError, KeyError, OSError, AttributeError):
        app.add_exception_handler(kind, invalid)

    @app.post("/api/login")
    def login(request: Request, payload: dict):
        secret = payload.get("token", "")
        role = access(secret, token, viewer, read_only)
        if not role:
            return JSONResponse({"error": "invalid token"}, 401)
        response = JSONResponse({"role": role})
        response.set_cookie(
            "puzuo",
            secret,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
            path="/api",
        )
        return response

    @app.post("/api/logout")
    def logout():
        response = JSONResponse({"ok": True})
        response.delete_cookie("puzuo", path="/api")
        return response


def updates(app, workspace, jobs, token):
    def state(request: Request):
        return {
            **workspace.state(),
            "role": request.state.role,
            "jobs": jobs.list(),
            "authenticated": bool(token),
        }

    app.get("/api/state")(state)

    @app.get("/api/events")
    async def events(request: Request):
        async def stream():
            previous = None
            while not await request.is_disconnected():
                snapshot = await run_in_threadpool(state, request)
                encoded = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
                revision = hashlib.sha256(encoded.encode()).digest()
                if previous != revision or any(
                    j["status"] in ("running", "stopping") for j in snapshot["jobs"]
                ):
                    yield f"data: {encoded}\n\n"
                    previous = revision
                else:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(2)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )


def editor_routes(app, workspace):
    @app.get("/api/run")
    def get_run(path: str):
        return workspace.details(path)

    @app.get("/api/document")
    def document(path: str):
        return workspace.document(path)

    @app.get("/api/slots")
    def slots():
        from ..core.kinds import describe_slots

        return describe_slots()

    @app.get("/api/components")
    def catalog():
        return workspace.catalog()

    @app.get("/api/component-index")
    def component_index():
        from ..cli.index import index_path, load_index, select
        from ..core.registry import Registry

        releases = load_index(index_path())
        installed = Registry().packs
        upgrades = {
            row["package"]: row["version"]
            for row in select(releases, "outdated", installed)
        }
        fields = (
            "package",
            "version",
            "installed",
            "requires_puzuo",
            "compatible",
            "summary",
            "pins",
        )
        return [
            {
                **{key: row[key] for key in fields},
                "upgrade": upgrades.get(row["package"]),
            }
            for row in select(releases, "search", installed)
        ]

    @app.post("/api/discover")
    def discovery(payload: dict):
        return discover(workspace.catalog(), payload, explain=DISCOVERY_GROUPS)

    @app.post("/api/draft")
    def draft(payload: dict):
        return workspace.draft(
            payload["path"], payload["source"], payload.get("changes")
        )

    def recipe_input(payload):
        path = workspace.path(payload["path"], under="recipes")
        if path.suffix not in (".yaml", ".yml"):
            raise ValueError("Choose a recipe file under recipes/")
        content = payload["source"].encode("utf-8")
        workspace.validate_paths(path, definition(path, content=content))
        return path, content

    @app.post("/api/preview")
    def preview_draft(payload: dict):
        # Edit access is required because loading a recipe executes project code.
        from ..check import preview
        from .workspace import diagnostic_lines

        path, content = recipe_input(payload)
        scope = payload.get("scope", "train")
        if scope not in ("recipe", "train"):
            raise ValueError("Expected recipe or train scope")
        report = preview(path, scope=scope, content=content)
        return {
            "ok": report["ok"],
            "coverage": report["coverage"],
            "conflicts": diagnostic_lines(path, content, report["conflicts"]),
            "execution": report.get("execution"),
        }

    @app.post("/api/geometry")
    def geometry(payload: dict):
        from ..analysis import analyze

        path, content = recipe_input(payload)
        info = analyze(path, content=content, device="cpu")
        return {
            k: info[k]
            for k in (
                "architecture",
                "shapes",
                "memory_bytes",
                "parallelism",
                "tokens",
                "warnings",
            )
        }

    @app.post("/api/save")
    def save(payload: dict):
        return workspace.save(
            payload["path"], payload["source"], payload.get("revision")
        )


def action_routes(app, workspace, jobs):
    @app.post("/api/tag")
    def tag(payload: dict):
        with workspace.lock:
            result = annotate(
                workspace.run(payload["path"]),
                tags=payload.get("tags"),
                note=payload.get("note"),
                replace="tags" in payload,
            )
            workspace.updated = 0
            return result

    @app.post("/api/compare")
    def compare(payload: dict):
        report = compare_runs(
            [workspace.run(p) for p in payload["paths"]],
            payload.get("split", "validation"),
        )
        if fmt := payload.get("format"):
            return Response(report_text(report, fmt), media_type="text/plain")
        return report

    @app.post("/api/jobs")
    def start(payload: dict):
        return jobs.start(payload)

    @app.get("/api/jobs/{key}")
    def get_job(key: str):
        return jobs.details(key)

    @app.post("/api/jobs/{key}/stop")
    def stop(key: str):
        return jobs.stop(key)

    @app.get("/api/download")
    def download(path: str):
        return archive(workspace, path)


def main(argv=None, *, prog=None):
    import uvicorn

    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path.cwd())
    bind = parser.add_mutually_exclusive_group()
    bind.add_argument(
        "--host",
        default="127.0.0.1",
        help="non-local binds require PUZUO_DASHBOARD_TOKEN",
    )
    bind.add_argument(
        "--lan",
        action="store_true",
        help="share on a trusted LAN with a generated or configured access token",
    )
    parser.add_argument(
        "--port", default=7860, type=int, help="default 7860, use 0 for a free port"
    )
    parser.add_argument(
        "--read-only", action="store_true", help="disable edits and job creation"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    token = os.getenv("PUZUO_DASHBOARD_TOKEN", "")
    generated = secrets.token_urlsafe(24) if args.lan and not token else ""
    try:
        app = create_app(
            args.directory,
            token=token or generated,
            viewer=os.getenv("PUZUO_DASHBOARD_VIEW_TOKEN", ""),
            read_only=args.read_only,
            remote=args.lan or args.host not in LOCAL,
        )
        if args.lan:
            from .lan import serve

            return serve(app, args.port, generated, args.read_only)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    uvicorn.run(
        app, host=args.host, port=args.port, access_log=False, proxy_headers=False
    )
