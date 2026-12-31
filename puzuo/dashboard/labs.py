"""Project-scoped access to datasets, evaluation, deployments and maintenance."""

from fastapi.responses import Response

from ..data.tools import browse, transform, inspect, preview_record
from ..models import manage
from ..runs.maintenance import maintain
from ..runs.storage import read_json
from ..reports import html_report, filter_predictions
from ..recipe.configuration import definition


def routes(app, workspace, jobs):
    datasets(app, workspace)
    deployments(app, workspace, jobs)
    archives(app, workspace)
    evaluations(app, workspace)
    services(app, jobs)


def datasets(app, workspace):
    @app.get("/api/dataset")
    def dataset(path: str, search: str = "", offset: int = 0, task: str | None = None):
        source = workspace.path(path, under="data")
        if source.suffix not in (".jsonl", ".csv", ".json", ".parquet"):
            raise ValueError("select a dataset")
        return browse(source, search=search, offset=offset, task=task)

    @app.post("/api/data")
    def data(payload: dict):
        action = payload["action"]
        if action in ("preview", "validate"):
            recipe = workspace.path(payload["path"], under="recipes")
            workspace.validate_paths(recipe, definition(recipe))
            if action == "validate":
                return inspect(recipe, validate=True)
            return preview_record(
                recipe,
                line=int(payload.get("line", 1)),
                split=payload.get("split", "train"),
            )
        source = workspace.path(payload["path"], under="data")
        if action == "inspect":
            return inspect(source)
        if action not in ("split", "convert", "deduplicate"):
            raise ValueError("unknown data operation")
        result = transform(
            action,
            source,
            workspace.path(payload["output"], under="data"),
            seed=int(payload.get("seed", 42)),
            fraction=float(payload.get("fraction", 0.2)),
        )
        workspace.updated = 0
        return result

    @app.get("/api/diagnostics")
    def diagnostics():
        from ..cli.config import doctor

        return doctor(workspace.root)


def deployments(app, workspace, jobs):
    @app.get("/api/models")
    def models():
        return manage("list", root=workspace.path("models", under="models"))

    @app.post("/api/models")
    def model(payload: dict):
        action = payload["action"]
        folder = workspace.path("models", under="models")
        if action == "register":
            path = workspace.path(payload["path"], under="outputs")
            report = (
                workspace.path(payload["report"], under="outputs")
                if payload.get("report")
                else None
            )
            return manage(
                "register",
                root=folder,
                key=path,
                name=payload.get("name"),
                description=payload.get("description", ""),
                report=report,
            )
        if action not in ("delete", "show"):
            raise ValueError("unknown model operation")
        return manage(
            action, root=folder, key=payload["key"], apply=payload.get("apply") is True
        )


def archives(app, workspace):
    @app.get("/api/storage")
    def storage():
        paths = workspace.path("outputs", under="outputs")
        return {
            "trash": [
                str(p.parent.relative_to(workspace.root))
                for p in paths.glob("**/.trash/*/receipt.json")
                if p.resolve().is_relative_to(paths)
            ],
            "archives": workspace.listed("archives", "*.zip"),
        }

    @app.post("/api/storage")
    def operate(payload: dict):
        action = payload["action"]
        area = (
            "archives"
            if action == "restore" and payload["path"].endswith(".zip")
            else "outputs"
        )
        path = workspace.path(payload["path"], under=area)
        output = None
        if payload.get("output"):
            output = workspace.path(
                payload["output"],
                under="archives" if action == "archive" else "outputs",
            )
        args = {
            k: payload[k]
            for k in ("name", "mode", "older_than", "failed")
            if k in payload
        }
        if (
            action in ("purge", "restore")
            and area == "outputs"
            and path.parent.name != ".trash"
        ):
            raise ValueError("choose a trash receipt")
        if action == "restore" and area == "outputs":
            receipt = read_json(path / "receipt.json")
            for entry in receipt["paths"]:
                workspace.path(path.parent.parent / entry, under="outputs")
        result = maintain(
            action, path, output=output, apply=payload.get("apply") is True, **args
        )
        workspace.updated = 0
        return result


def evaluations(app, workspace):
    @app.get("/api/evaluations")
    def reports():
        return {
            "reports": workspace.listed("outputs", "reports/*.json"),
            "predictions": workspace.listed("outputs", "reports/*.jsonl"),
        }

    def artifact(value, suffix):
        path = workspace.path(value, under="outputs")
        if path.parent.name != "reports" or path.suffix != suffix:
            raise ValueError("expected an evaluation artifact")
        return path

    @app.get("/api/evaluation")
    def report(path: str, download: bool = False):
        result = read_json(artifact(path, ".json"))
        if download:
            return Response(
                html_report(result),
                media_type="text/html",
                headers={"Content-Disposition": "attachment; filename=evaluation.html"},
            )
        return result

    @app.get("/api/errors")
    def errors(
        path: str,
        other: str = "",
        mode: str = "wrong",
        task: str = "",
        label: str = "",
        minimum: float = 0,
        maximum: float = 1,
        offset: int = 0,
        paged: bool = False,
    ):
        if offset < 0:
            raise ValueError("offset cannot be negative")
        paths = [artifact(v, ".jsonl") for v in (path, other) if v]
        rows = filter_predictions(
            paths, mode=mode, task=task, label=label, minimum=minimum, maximum=maximum
        )
        from itertools import islice

        items = list(islice(rows, offset, offset + 51))
        if paged:
            return {"items": items[:50], "more": len(items) > 50}
        return items[:50]


def services(app, jobs):
    @app.post("/api/service")
    def service(payload: dict):
        import json
        import http.client

        info = jobs.details(payload["id"])
        if info["action"] != "serve" or info["status"] != "running":
            raise ValueError("service not running")
        conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=30)
        try:
            if "request" in payload:
                conn.request(
                    "POST",
                    "/predict",
                    json.dumps(payload["request"]),
                    {"Content-Type": "application/json"},
                )
            else:
                conn.request("GET", "/metrics")
            response = conn.getresponse()
            result = json.loads(response.read())
            if response.status != 200:
                raise ValueError(str(result))
            return result
        finally:
            conn.close()
