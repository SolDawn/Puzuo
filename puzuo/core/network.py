"""Execute a compiled multi-input token graph before per-question readout."""

import math
from collections import Counter

import torch
from torch import nn

from ..media import FeatureStream
from .media import encode_media
from .attention import BackboneBatch
from .backbones import backbone_adapter
from .catalog import implementation
from ..recipe.network import geometry, invalid, tower_inputs


def positions_for_embeddings(x):
    """Sinusoidal positions for raw embedding streams with no encoder of their own."""
    frequencies = torch.arange(0, x.size(-1), 2, device=x.device, dtype=torch.float32)
    phase = torch.arange(x.size(1), device=x.device)[:, None] * torch.exp(
        -math.log(10000) * frequencies / x.size(-1)
    )
    return (
        x.float()
        + torch.stack((phase.sin(), phase.cos()), -1).flatten(1)[:, : x.size(-1)]
    )


def apply_layer(layer, sources, width, field):
    first = sources[0]
    if hasattr(layer, "forward_streams"):
        result = layer.forward_streams(sources)
    else:
        result = layer(tuple(s.tokens for s in sources), tuple(s.mask for s in sources))
    if isinstance(result, tuple) and len(result) == 2:
        x, mask = result
        preserve = mask is first.mask
        result = FeatureStream(
            x,
            mask,
            first.modality if len(sources) == 1 else "mixed",
            first.positions if preserve else None,
            first.metadata if preserve else {},
        )
    if not isinstance(result, FeatureStream):
        invalid(field, "expected (tokens, mask) or FeatureStream")
    try:
        result.validate(first.tokens.size(0), width)
    except ValueError as exc:
        invalid(field, str(exc))
    return FeatureStream(
        result.tokens.masked_fill(~result.mask[..., None], 0),
        result.mask,
        result.modality,
        result.positions,
        result.metadata,
    )


class TokenGraph(nn.Module):
    def __init__(self, plan, width, auxiliary):
        super().__init__()
        self.plan = plan
        self.inputs = plan["inputs"]
        self.max_streams_per_call = 4
        self.output = plan["output"]
        factories = {
            n["block"]["name"]: implementation("blocks", n["block"]["name"])
            for n in plan["nodes"]
            if "block" in n
        }
        self.widths = geometry(
            plan,
            width,
            auxiliary,
            lambda name: getattr(factories[name], "shape", "same"),
        )
        self.uses = Counter(key for node in plan["nodes"] for key in node["from"])
        self.stacks = nn.ModuleList()
        self.indices = {}
        for node in plan["nodes"]:
            if "share" in node:
                self.indices[node["id"]] = self.indices[node["share"]]
                continue
            self.indices[node["id"]] = len(self.stacks)
            block = node["block"]
            sizes = [self.widths[k] for k in node["from"]]
            stack = nn.ModuleList()
            for _ in range(1 if node["tie"] else node["repeat"]):
                op = factories[block["name"]].build(tuple(sizes), block["options"])
                if not isinstance(op, nn.Module):
                    invalid(
                        node["field"] + ".block", "build must return a torch module"
                    )
                stack.append(op)
                sizes = [self.widths[node["id"]]]
            self.stacks.append(stack)
        self.repeats = [node["repeat"] for node in plan["nodes"] if "block" in node]

    def forward(self, streams, readout, *, target=None, required=None, towers=None):
        def capture(name, value):
            if towers is not None and name in towers:
                x, mask = value.tokens, value.mask
                towers[name] = readout(x, mask, mask.sum(1), None).float()

        values = {
            name: value
            if isinstance(value, FeatureStream)
            else FeatureStream(*value, "text")
            for name, value in streams.items()
        }
        for key, value in values.items():
            capture(key, value)
        uses = self.uses.copy()
        for node in self.plan["nodes"]:
            name = node["id"]
            if required is not None and name not in required:
                continue
            index = self.indices[name]
            stack = self.stacks[index]
            sources = tuple(values[k] for k in node["from"])
            for key in node["from"]:
                uses[key] -= 1
                if not uses[key]:
                    del values[key]
            for step in range(self.repeats[index]):
                layer = stack[step if len(stack) > 1 else 0]
                sources = (
                    apply_layer(
                        layer, sources, self.widths[name], node["field"] + ".block"
                    ),
                )
            values[name] = sources[0]
            capture(name, values[name])
        final = values[target or self.output]
        x, mask = final.tokens, final.mask
        return readout(x, mask, mask.sum(1), None).float()

    def probe(self, readout):
        streams = {}
        for entry in self.inputs:
            name = entry["id"]
            n = 3 + next(
                j for j, v in enumerate(self.inputs) if v["source"] == entry["source"]
            )
            mask = torch.arange(n)[None, :] < torch.tensor([[n], [n - 1]])
            streams[name] = (torch.zeros(2, n, self.widths[name]), mask)
        return self(streams, readout)

    def tower(self, target):
        entry, required = tower_inputs(self.plan, target)
        return [entry], required

    def encode(
        self, model, batch, sizes, readout, amp, *, target=None, towers=None, media=None
    ):
        entries, required = (
            self.tower(target) if target is not None else (self.inputs, None)
        )
        if (
            batch.packed is not None
            or sizes is None
            or sizes.shape != (batch.ids.size(0), len(entries))
        ):
            raise ValueError("network requires separate token lengths for every input")
        device = batch.device
        ids = batch.ids.to(device)
        # Schedule by host lengths, before any GPU copies. Avoid a GPU-to-host
        # synchronization per branch, including on variable-length backends.
        sizes = sizes.cpu()
        limits = sizes.amax(0).tolist()
        starts = sizes.cumsum(1) - sizes
        streams = {}
        for i, entry in enumerate(entries):
            if "media" not in entry:
                continue
            length = limits[i]
            off = torch.arange(length, device=device)
            mask = off[None, :] < sizes[:, i, None].to(device)
            indices = starts[:, i, None].to(device) + off
            tokens = ids.gather(1, indices.masked_fill(~mask, 0))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                streams[entry["id"]] = encode_media(model, entry, media, tokens, mask)
        aliases = repeated_streams(entries, model, batch.ids, sizes, starts)
        for group in encoder_groups(
            entries, limits, self.max_streams_per_call, aliases
        ):
            encoder = entries[group[0]]["encoder"]
            width = max(limits[i] for i in group)
            lengths = sizes[:, group].T.reshape(-1)
            offsets = torch.arange(width, device=device)
            mask = offsets[None, :] < lengths.to(device)[:, None]
            positions = starts[:, group].T.reshape(-1, 1).to(device) + offsets
            indices = positions.masked_fill(~mask, 0).view(len(group), len(ids), width)
            tokens = ids.gather(1, indices.transpose(0, 1).reshape(len(ids), -1))
            tokens = (
                tokens.view(len(ids), len(group), width)
                .transpose(0, 1)
                .reshape(-1, width)
                .masked_fill(~mask, 0)
            )
            if encoder == "embedding":
                state = positions_for_embeddings(model.get_input_embeddings()(tokens))
            else:
                encoder_model = (
                    model
                    if encoder == "main"
                    else model.puzuo_auxiliaries[int(encoder[4:])]
                )
                inputs = BackboneBatch(
                    tokens,
                    mask,
                    lengths,
                    torch.zeros_like(lengths),
                    device,
                    batch.attention,
                )
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    state = backbone_adapter(
                        encoder_model.config.model_type
                    ).forward_hidden(encoder_model, inputs)
            state = state.float().masked_fill(~mask[..., None], 0)
            for i, x, valid in zip(
                group, state.chunk(len(group)), mask.chunk(len(group)), strict=True
            ):
                streams[entries[i]["id"]] = (x[:, : limits[i]], valid[:, : limits[i]])
        for i, original in aliases.items():
            streams[entries[i]["id"]] = streams[entries[original]["id"]]
        return self(streams, readout, target=target, required=required, towers=towers)


def repeated_streams(entries, model, ids, sizes, starts):
    """Share identical text on the same eval encoder; keep stochastic training independent."""
    aliases = {}
    seen = {}
    if ids.device.type != "cpu":
        return aliases
    for i, entry in enumerate(entries):
        if "media" in entry:
            continue
        encoder = entry["encoder"]
        key = (encoder, entry["source"])
        j = seen.setdefault(key, i)
        if i == j or not torch.equal(sizes[:, i], sizes[:, j]):
            continue
        owner = (
            model
            if not encoder.startswith("aux.")
            else model.puzuo_auxiliaries[int(encoder[4:])]
        )
        if owner.training:
            continue
        # Prepared inputs can come from external processors. Compare actual IDs too.
        if all(
            torch.equal(row[a : a + n], row[b : b + n])
            for row, (a, b), n in zip(
                ids, starts[:, [i, j]].tolist(), sizes[:, i].tolist(), strict=True
            )
        ):
            aliases[i] = j
    return aliases


def encoder_groups(entries, limits, cap, aliases=()):
    """Combine similarly sized streams using the same encoder, never their attention contexts."""
    groups = {}
    for i, entry in enumerate(entries):
        if "media" in entry or i in aliases:
            continue
        key = entry["encoder"]
        groups.setdefault(key, []).append(i)
    for indices in groups.values():
        group = []
        for i in sorted(indices, key=limits.__getitem__):
            if group and (len(group) >= cap or limits[i] * 4 > limits[group[0]] * 5):
                yield group
                group = []
            group.append(i)
        yield group
