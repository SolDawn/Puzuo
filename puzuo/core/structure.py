"""Trainable feature transforms and independent heads share one checkpoint module."""

import torch
from torch import nn

from .catalog import implementation
from .contracts import DiagnosticError, WidthMismatch
from .heads import DecisionHead, build_head
from .registry import parameters


def layer_width(spec, hidden_size):
    graph = spec["components"]["head"].get("graph", {})
    return hidden_size * len(graph.get("layers", [-1])) + sum(
        e["hidden_size"] for e in graph.get("backbones", ())
    )


def transform(group, entry, width, *args):
    name = entry["name"]
    factory = implementation(group, name)
    options = parameters(
        getattr(factory, "parameters", {}), entry["options"], f"{group}/{name}"
    )
    if check := getattr(factory, "validate", None):
        check(options)
    module, output = factory.build(width, *args, options)
    if not isinstance(module, nn.Module) or type(output) is not int or output < 1:
        raise ValueError(
            f"{group}/{name}.build must return a module and positive output width"
        )
    return module, output


class FeatureGraph(nn.Module):
    def __init__(self, graph, base, width, output_size, device):
        super().__init__()
        self.feature_layers = tuple(graph.get("layers", ()))
        self.input_widths = [width] * len(self.feature_layers) + [
            e["hidden_size"] for e in graph.get("backbones", ())
        ]
        self.align = nn.ModuleList(
            [
                nn.Identity() if n == width else nn.Linear(n, width, bias=False)
                for n in (self.input_widths if self.feature_layers else ())
            ]
        )
        self.width = width
        self.fusion = None
        if self.feature_layers:
            self.fusion, width = transform(
                "fusions", graph["fusion"], width, len(self.input_widths)
            )
        if "network" in graph:
            from .network import TokenGraph

            self.token_graph = TokenGraph(graph["network"], width, self.input_widths)
            width = self.token_graph.widths[self.token_graph.output]
        self.connections = graph.get("connections", [])
        width = self.build_projectors(graph.get("projector", ()), width)
        if decoder := graph.get("decoder"):
            factory = implementation("decoders", decoder["name"])
            if len(decoder["options"]["tags"]) != output_size:
                raise ValueError(
                    "decoder.tags must match the number of scoring head outputs"
                )
            self.decoder = factory.build(output_size, decoder["options"])
            if not isinstance(self.decoder, nn.Module) or (
                getattr(factory, "structured", False)
                and not callable(getattr(self.decoder, "nll", None))
            ):
                raise ValueError(
                    "decoder.build must return a module with nll for structured decoding"
                )
        self.sharded = False
        self.branches = nn.ModuleDict()
        self.task_scorers = {}
        self.output_size = output_size
        if routes := graph.get("branches"):
            for kind, branch in routes.items():
                scorer = build_head(branch["head"], width, branch["size"], device)
                self.branches[kind] = scorer.module
                self.task_scorers[kind] = scorer
        else:
            self.shared = build_head(base, width, output_size, device)
            self.head = self.shared.module

    def build_projectors(self, parts, width):
        self.widths = [width]
        self.projector_inputs = []
        pieces = []
        for i, part in enumerate(parts):
            link = self.connections[i] if self.connections else {}
            source = self.widths[link.get("from", i - 1) + 1]
            self.projector_inputs.append(source)
            if "share" in link:
                ref = link["share"]
                if self.projector_inputs[ref] != source:
                    raise DiagnosticError(
                        WidthMismatch(self.projector_inputs[ref], source).at(i, "share")
                    )
                module, width = pieces[ref], self.widths[ref + 1]
            else:
                try:
                    module, width = transform("projectors", part, source)
                except WidthMismatch as exc:
                    raise DiagnosticError(exc.at(i, "input_size")) from exc
            if "add" in link and self.widths[link["add"] + 1] != width:
                raise DiagnosticError(
                    WidthMismatch(self.widths[link["add"] + 1], width).at(i, "add")
                )
            if "when" in link and width != source:
                raise DiagnosticError(WidthMismatch(source, width).at(i, "when"))
            self.widths.append(width)
            pieces.append(module)
        self.projector = nn.Sequential(*pieces)
        return width

    def features(self, x, kinds=None):
        if self.fusion is not None:
            parts = x.split(self.input_widths, dim=-1)
            x = self.fusion(
                torch.stack(
                    [op(part) for op, part in zip(self.align, parts, strict=True)],
                    dim=-2,
                )
            )
        if not self.connections:
            return self.projector(x)
        values = [x]
        for i, layer in enumerate(self.projector):
            link = self.connections[i]
            source = values[link.get("from", i - 1) + 1]
            value = layer(source)
            if "add" in link:
                value = value + values[link["add"] + 1]
            if "when" in link:
                if kinds is None:
                    raise ValueError("conditional projectors require task labels")
                selected = torch.tensor(
                    [k in link["when"] for k in kinds], device=x.device
                )
                value = torch.where(selected[:, None], value, source)
            values.append(value)
        return values[-1]

    def forward(self, x, counts=None):
        return self.shared.score_questions(self.features(x), counts)

    def candidates(self, x, counts=None):
        return self.shared.score_candidates(self.features(x), counts)

    def parameter_routes(self):
        """Map routed parameter identities to the views that actually use them."""
        owners: dict[int, set[str]] = {}
        for kind, head in self.branches.items():
            modules = [head]
            # Follow active projector edges from the output. A skipped 'when'
            # returns its source directly, bypassing both the layer and 'add'.
            used = {len(self.connections) - 1}
            for i in reversed(range(len(self.connections))):
                if i not in used:
                    continue
                link = self.connections[i]
                used.add(link.get("from", i - 1))
                if "when" in link and kind not in link["when"]:
                    continue
                modules.append(self.projector[i])
                if "add" in link:
                    used.add(link["add"])
            for module in modules:
                for parameter in module.parameters():
                    owners.setdefault(id(parameter), set()).add(kind)
        return owners

    def route(self, x, counts, kinds, width):
        if not kinds or len(kinds) != x.size(0):
            raise ValueError(
                "independent scoring heads require a task for every feature vector"
            )
        x = self.features(x, kinds)
        result = x.new_zeros((x.size(0), width))
        groups = {}
        for i, kind in enumerate(kinds):
            groups.setdefault(kind, []).append(i)
        for kind, indices in groups.items():
            if kind not in self.task_scorers:
                raise ValueError(f"no scoring head for task {kind}")
            idx = torch.tensor(indices, device=x.device)
            sizes = counts.to(x.device)[idx] if counts is not None else None
            values = self.task_scorers[kind].score_questions(x[idx], sizes)
            if not isinstance(values, torch.Tensor) or values.shape != (
                len(indices),
                self.task_scorers[kind].output_rows,
            ):
                raise ValueError(
                    f"heads.{kind} must score every task label exactly once"
                )
            values = nn.functional.pad(
                values[:, :width], (0, max(0, width - values.size(-1)))
            )
            result = result.index_copy(0, idx, values.to(result.dtype))
        if self.training and self.sharded:
            # FSDP reduce-scatter must cover identical parameter sets on every rank,
            # including ranks whose microbatch has no examples for this branch.
            for kind, head in self.branches.items():
                if kind not in groups:
                    for param in head.parameters():
                        result = result + param.flatten()[0] * 0
        return result


def graph_head(config, width, output_size, device):
    base = dict(config)
    graph = base.pop("graph")
    module = FeatureGraph(graph, base, width, output_size, device).to(
        device=device, dtype=torch.float32
    )
    if module.task_scorers:
        return DecisionHead(module, output_size, False, uses_option_counts=True)
    head = module.shared
    return DecisionHead(
        module,
        head.output_rows,
        head.candidate_only,
        FeatureGraph.candidates if head.candidate_scorer else None,
        head.uses_option_counts,
        head._factory,
    )
