"""Resolve GPU indices within the caller's allocation before loading a model."""

import os
import subprocess
import sys

from ..recipe.distributed import distributed_settings, gpu_indices


def visible_devices(request, count, visible):
    indices = gpu_indices(request)
    if indices == "auto":
        indices = list(range(count))
    if not indices or max(indices) >= count:
        raise ValueError(
            f"requested GPUs {request}, but only {count} CUDA devices are visible. Check CUDA_VISIBLE_DEVICES."
        )
    names = visible.split(",") if visible is not None else list(map(str, range(count)))
    if max(indices) >= len(names):
        raise ValueError("CUDA_VISIBLE_DEVICES does not match the detected devices")
    return [names[i].strip() for i in indices]


def recipe_devices(args):
    from ..recipe.pipeline import overrides, read_recipe

    if not args.model:
        return None
    path = args.model.expanduser()
    if path.is_dir():
        path /= "model.yaml"
    try:
        raw = read_recipe(path, changes=overrides(args.settings))
    except (ValueError, OSError):
        # Let the regular diagnostic path render invalid YAML and inheritance.
        return None
    return distributed_settings(raw).get("devices")


def topology(args):
    nodes, rank = getattr(args, "nodes", 1), getattr(args, "node_rank", 0)
    retries = getattr(args, "max_restarts", 0)
    if nodes < 1 or not 0 <= rank < nodes or retries < 0:
        raise ValueError("invalid --nodes, --node-rank or --max-restarts")
    settings = [f"--max-restarts={retries}"] if retries else []
    if nodes == 1:
        return ["--standalone", *settings]
    if not args.master_addr or not 0 < args.master_port <= 65535:
        raise ValueError(
            "multi-node training requires --master-addr and a valid --master-port"
        )
    if retries and not args.run_id:
        raise ValueError(
            "use the same unique --run-id on every node for restart recovery"
        )
    if retries:
        # Elastic rendezvous notifies the other agents to rebuild their workers.
        return [
            f"--nnodes={nodes}",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint={args.master_addr}:{args.master_port}",
            f"--rdzv-id={args.run_id}",
            f"--rdzv-conf=is_host={str(rank == 0).lower()}",
            *settings,
        ]
    return [
        f"--nnodes={nodes}",
        f"--node-rank={rank}",
        f"--master-addr={args.master_addr}",
        f"--master-port={args.master_port}",
        f"--rdzv-id={args.run_id or 'puzuo'}",
        *settings,
    ]


def launch(args, argv):
    if "LOCAL_RANK" in os.environ or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if args.gpus and not os.environ.get("PUZUO_LAUNCHED"):
            raise ValueError("use either torchrun or --gpus, not both")
        return
    layout = topology(args)
    distributed = getattr(args, "nodes", 1) > 1 or getattr(args, "max_restarts", 0) > 0
    if args.device is not None and distributed:
        raise ValueError("use --gpus for a distributed launch")
    if args.device is not None:
        if args.gpus is not None:
            raise ValueError("choose either --device or --gpus")
        return
    request = args.gpus if args.gpus is not None else recipe_devices(args)
    if request is None:
        if not distributed:
            return
        request = "auto"
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    names = visible_devices(request, torch.cuda.device_count(), visible)
    if len(names) == 1 and not distributed:
        args.device = "cuda:" + str(0 if request == "auto" else gpu_indices(request)[0])
        return
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(names), "PUZUO_LAUNCHED": "1"}
    if getattr(args, "nodes", 1) > 1 and getattr(args, "max_restarts", 0):
        # A replacement worker must never pick up the previous NCCL bootstrap
        # address when only one of the agents increments its restart counter.
        env["TORCH_DISABLE_SHARE_RDZV_TCP_STORE"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        *layout,
        f"--nproc-per-node={len(names)}",
        "--module",
        "puzuo",
        "train",
        *argv,
    ]
    print(
        f"Puzuo  /  Launch  /  {len(names)} GPUs  /  {env['CUDA_VISIBLE_DEVICES']}",
        file=sys.stderr,
    )
    code = subprocess.run(cmd, env=env).returncode
    if code:
        raise SystemExit(code if code > 0 else 128 - code)
    return True
