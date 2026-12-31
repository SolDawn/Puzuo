"""Inspect recipe defaults and compare fully resolved configurations."""

import argparse
from difflib import unified_diff
import json
from pathlib import Path
import shutil
import sys
import platform

from ..core.catalog import active_component_dir
from ..core.discovery import available_components
from ..recipe.formatting import recipe_yaml
from ..recipe.model_directory import load_model
from ..recipe.pipeline import overrides
from ..recipe.fingerprints import versions


def resolve(path, settings=None):
    model = load_model(path, require_train=False, changes=settings)
    exp = model.experiment
    plugins = {
        f"{g}/{n}": {
            "options": code.options or {},
            "order": code.order,
            "source": model.origins[f"{g}/{n}"],
            "sha256": code.fingerprint(),
            "dependencies": code.dependencies or {},
        }
        for (g, n), code in exp.component_code.items()
    }
    sections = {**exp.components, "template": exp.components["template"]["name"]}
    result = {
        "name": model.name,
        **sections,
        "data": {**exp.data, **exp.data_files},
        "output": exp.output_dir,
        "training": exp.training,
        "deployment": exp.deployment,
        "plugins": plugins,
    }
    return json.loads(json.dumps(result, default=str))


def doctor(directory=None, *, verify_cache=False):
    from .health import locations, audit_cache
    from ..core.registry import Registry
    from ..cache import cache_root

    rows = list(available_components(active_component_dir(directory)))
    errors = [r for r in rows if "error" in r or "unresolved" in r]
    result = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "packages": versions(
            (
                "torch",
                "peft",
                "transformers",
                "torchao",
                "accelerate",
                "safetensors",
                "fastapi",
                "pyarrow",
            )
        ),
        "cache": str(cache_root()),
        "paths": locations(directory),
        "packs": Registry(active_component_dir(directory)).packs,
        "free_gib": round(shutil.disk_usage(directory or ".").free / 2**30, 2),
        "components": len(rows),
        "errors": errors,
    }
    if verify_cache:
        result["cache_integrity"] = audit_cache()
    try:
        import torch

        result.update(
            cuda=torch.version.cuda,
            devices=[
                {
                    "id": i,
                    "name": torch.cuda.get_device_name(i),
                    "free_gib": round(torch.cuda.mem_get_info(i)[0] / 2**30, 2),
                }
                for i in range(torch.cuda.device_count())
            ],
        )
    except (ImportError, RuntimeError) as exc:
        result["cuda_error"] = str(exc)
    return result


def schema(directory=None):
    path = Path(__file__).resolve().parents[1] / "schemas/model.schema.json"
    result = json.loads(path.read_bytes())
    from ..core.kinds import describe_slots

    result["x-slots"] = describe_slots()
    from .reference import refine_schema

    rows = list(available_components(active_component_dir(directory)))
    refine_schema(result, rows)
    result["x-components"] = {
        f"{r['group']}/{r['name']}": {
            k: r.get(k) for k in ("description", "parameters", "source", "status")
        }
        for r in rows
        if r.get("name")
    }
    return result


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    if prog == "puzuo doctor":
        parser.add_argument(
            "--verify-cache",
            action="store_true",
            help="Read and check local cache entries without changing them",
        )
    else:
        parser.add_argument("action", choices=("resolve", "diff", "schema"))
        parser.add_argument("files", nargs="*", type=Path)
        parser.add_argument("--set", action="append", dest="settings")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if prog == "puzuo doctor":
            result = doctor(verify_cache=args.verify_cache)
        elif args.action == "schema":
            result = schema()
            args.json = True
        else:
            if len(args.files) != (2 if args.action == "diff" else 1):
                parser.error("resolve takes one recipe, diff takes two")
            result = resolve(args.files[0], overrides(args.settings))
            if args.action == "diff":
                other = resolve(args.files[1])

                def lines(value):
                    return recipe_yaml(value, sort_keys=True).splitlines()

                result = list(
                    unified_diff(
                        lines(result),
                        lines(other),
                        str(args.files[0]),
                        str(args.files[1]),
                        lineterm="",
                    )
                )
                if not args.json:
                    print("\n".join(result) or "No differences")
                    return
        print(
            json.dumps(result, ensure_ascii=False, indent=2)
            if args.json
            else recipe_yaml(result)
        )
        if (
            prog == "puzuo doctor"
            and args.verify_cache
            and not result["cache_integrity"]["ok"]
        ):
            parser.exit(2)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
