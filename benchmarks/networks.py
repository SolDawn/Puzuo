"""Time forward + backward through token graphs on a local Qwen3-0.6B."""

import argparse
import json
from pathlib import Path
import statistics
from time import perf_counter

import torch
import yaml

from puzuo.core.attention import BackboneBatch
from puzuo.core.backbones import load_backbone, resolve_backbone
from puzuo.core.catalog import BUNDLED_COMPONENTS
from puzuo.core.discovery import available_components
from puzuo.core.network import TokenGraph
from puzuo.core.readouts import resolve_readout
from puzuo.recipe.network import declared_network


def trial(model, graph, device, length, steps):
    # Fixed inputs exclude tokenization and disk I/O. No optimizer or task heads.
    count = 8
    ids = torch.randint(1, 16000, (count, length * 2))
    sizes = torch.full((count, 2), length)
    batch = BackboneBatch(
        ids,
        ids != 0,
        sizes.sum(1),
        torch.zeros(count, dtype=torch.long),
        device,
        "causal",
    )
    read = resolve_readout("question-mean")

    def step():
        graph.zero_grad(set_to_none=True)
        output = graph.encode(model, batch, sizes, read, True)
        output.square().mean().backward()
        return output.detach()

    for _ in range(6):
        step()
    graph.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    times = []
    for _ in range(steps):
        start = perf_counter()
        output = step()
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated()
    if not torch.isfinite(output).all() or any(
        not torch.isfinite(p.grad).all()
        for p in graph.parameters()
        if p.grad is not None
    ):
        raise ValueError("nonfinite output or gradient")
    return dict(
        stream_length=length,
        batch=count,
        steps=steps,
        median_ms=round(statistics.median(times), 3),
        peak_delta_mib=round((peak - baseline) / 2**20, 2),
        output_sum=output.sum().item(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=25)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    path = args.weights / "Qwen3-0.6B"
    cfg, _ = resolve_backbone(path, "causal")
    device = torch.device("cuda:0")
    model = (
        load_backbone(path, device, cfg, attention="causal")
        .eval()
        .requires_grad_(False)
    )
    catalog = list(available_components(BUNDLED_COMPONENTS))
    results = []
    for recipe in ("dual-tower", "hybrid"):
        torch.manual_seed(17)
        source = Path(__file__).resolve().parents[1] / "recipes" / recipe / "model.yaml"
        raw = yaml.safe_load(source.read_bytes())
        graph = TokenGraph(declared_network(raw, catalog), cfg.hidden_size, []).to(
            device
        )
        for length in (32, 128):
            results.append(
                dict(recipe=recipe, **trial(model, graph, device, length, args.steps))
            )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
