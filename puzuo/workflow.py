"""High-level API shared by scripts and notebooks. Training runs in a fresh process."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

PathLike = str | Path
Record = dict[str, Any]


def components(project: PathLike | None = None) -> list[Record]:
    """Discover the active catalog, including local extensions and their contracts."""
    from .core.catalog import active_component_dir
    from .core.discovery import available_components

    return list(available_components(active_component_dir(project)))


def compatible(selection: Record, *, project: PathLike | None = None) -> Record:
    """Find possible assemblies for a partial selection without loading weights."""
    from .recipe.discovery import DISCOVERY_GROUPS, discover

    return discover(components(project), selection, explain=DISCOVERY_GROUPS)


def plan(recipe: PathLike, *, settings: Record | None = None) -> Record:
    """Compile a trusted recipe without scanning splits or materializing weights."""
    from .check import preview

    return preview(recipe, scope="recipe", settings=settings)


def check(
    recipe: PathLike,
    *,
    scope: str = "train",
    device: str | None = None,
    changes: Record | None = None,
) -> Record:
    """Return a structured check report. Inspect ok and conflicts before training."""
    from .check import check_recipe

    return check_recipe(
        Path(recipe),
        None,
        scope=scope,
        device=device,
        split=None,
        line=None,
        changes=changes,
    )


def _run(command: str, *paths: PathLike, **options: Any) -> str:
    # Keep CUDA allocations, CLI signal handlers and distributed state out of the caller.
    args = [sys.executable, "-m", "puzuo", command, *map(str, paths)]
    for name, value in options.items():
        if command == "export" and name in ("verify", "bundle") and value is False:
            args.append("--no-" + name)
            continue
        if value is None or value is False:
            continue
        if name == "settings":
            for key, item in value.items():
                args.extend(["--set", key + "=" + json.dumps(item)])
            continue
        args.append("--" + name.replace("_", "-"))
        if value is not True:
            args.append(str(value))
    return subprocess.run(
        args, check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def train(
    recipe: PathLike | None = None,
    *,
    resume: PathLike | None = None,
    best: bool = False,
    device: str | None = None,
    gpus: str | list[int] | None = None,
    nodes: int | None = None,
    node_rank: int | None = None,
    master_addr: str | None = None,
    master_port: int | None = None,
    run_id: str | None = None,
    max_restarts: int | None = None,
    max_steps: int | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
    settings: Record | None = None,
) -> Path:
    """Train or resume a run. Return the new run directory and stream logs to stderr."""
    if recipe is None and resume is None:
        raise ValueError("specify a recipe or resume directory")
    paths = [] if recipe is None else [recipe]
    return Path(
        _run(
            "train",
            *paths,
            resume=resume,
            best=best,
            device=device,
            gpus=",".join(map(str, gpus)) if isinstance(gpus, list) else gpus,
            nodes=nodes,
            node_rank=node_rank,
            master_addr=master_addr,
            master_port=master_port,
            run_id=run_id,
            max_restarts=max_restarts,
            max_steps=max_steps,
            eval_steps=eval_steps,
            save_steps=save_steps,
            settings=settings,
        )
    )


def evaluate(
    run: PathLike,
    *,
    best: bool = False,
    split: str | None = None,
    data: PathLike | None = None,
    output: PathLike | None = None,
    device: str | None = None,
    batch_size: int = 1,
) -> Record:
    """Evaluate a run, checkpoint or export and optionally save its report."""
    return json.loads(
        _run(
            "evaluate",
            run,
            best=best,
            split=split,
            data=data,
            output=output,
            device=device,
            batch_size=batch_size,
            json=True,
        )
    )


def export(
    run: PathLike,
    *,
    best: bool = False,
    output: PathLike | None = None,
    quantization: str | None = None,
    precision: str | None = None,
    verify: bool | None = None,
    bundle: bool | None = None,
    average: str | None = None,
    format: str | None = None,
    format_options: dict | None = None,
    include_component_code: bool = False,
    device: str | None = None,
) -> Path:
    """Publish a standalone model and return its location."""
    from .runs.checkpoints import run_checkpoint

    from .artifacts.formats import export_directory

    directory, checkpoint = run_checkpoint(Path(run), best=best)
    target = (
        Path(output).expanduser().resolve()
        if output
        else directory / export_directory(format, quantization)
    )
    _run(
        "export",
        checkpoint,
        output=target,
        device=device,
        quantization=quantization,
        precision=precision,
        verify=verify,
        bundle=bundle,
        average=average,
        format=format,
        format_options=json.dumps(format_options, allow_nan=False)
        if format_options is not None
        else None,
        include_component_code=include_component_code,
    )
    return target


def load_model(
    path: PathLike, *, device: str | None = None, trust_export_code: bool = False
):
    """Load once, then call model.predict(request) for each request."""
    from .inference import DecisionModel

    return DecisionModel(path, device=device, trust_export_code=trust_export_code)


def runs(
    directory: PathLike = "outputs",
    *,
    search: str = "",
    tags: Iterable[str] = (),
    status: str | None = None,
    sort: str = "path",
    descending: bool = False,
) -> list[Record]:
    """Query local run snapshots without allocating model weights."""
    from .runs.inspect import discover_runs
    from .runs.library import query_runs

    return query_runs(
        discover_runs(Path(directory).expanduser().resolve()),
        search=search,
        tags=tuple(tags),
        status=status,
        sort=sort,
        descending=descending,
    )


def compare(
    directories: Iterable[PathLike],
    *,
    split: str = "validation",
    output: PathLike | None = None,
) -> Record:
    """Return comparison rows, deltas and warnings. File format follows the suffix."""
    from .runs.comparison import compare_runs, save_report

    report = compare_runs(directories, split)
    if output:
        path = Path(output).expanduser()
        save_report(report, path, path.suffix.lstrip(".").lower())
    return report


def sweep(
    experiment: PathLike,
    *,
    dry_run: bool = False,
    devices: list[str] | None = None,
    retries: int | None = None,
    export_best: bool = False,
) -> Record:
    """Plan an experiment or run all selected trials, skipping completed work."""
    from .sweeps.engine import execute_sweep
    from .sweeps.planning import plan_sweep

    plan = plan_sweep(experiment)
    if dry_run:
        return plan
    return execute_sweep(
        plan, devices=devices, retries=retries, export_best=export_best
    )
