"""Attention masks and decision logits."""

import torch

from .attention import BackboneBatch
from .backbones import backbone_adapter
from .heads import Head
from .readouts import reads_candidates, resolve_readout, supports_packed


def read_hidden(
    model,
    ids,
    mask,
    lengths,
    prefixes,
    device,
    *,
    attention="causal",
    bf16_autocast=False,
    packed=None,
    readout=None,
    positions=None,
    layers=(),
    network=None,
    towers=None,
    stream_lengths=None,
    media=None,
):
    readout = resolve_readout("question-last") if readout is None else readout
    if packed is not None and not supports_packed(readout):
        raise ValueError("this readout does not support packed input")
    batch = BackboneBatch(ids, mask, lengths, prefixes, device, attention, packed)
    if network is not None:
        return network.encode(
            model,
            batch,
            stream_lengths,
            readout,
            bf16_autocast,
            towers=towers,
            media=media,
        )
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_autocast):
        adapter = backbone_adapter(model.config.model_type)
        if layers:
            if not hasattr(adapter, "forward_layers"):
                raise ValueError(
                    "selected backbone must implement forward_layers to select intermediate features"
                )
            states = adapter.forward_layers(model, batch, layers)
            if len(states) != len(layers):
                raise ValueError(
                    "backbone returned an incorrect number of hidden states"
                )
            pooled = [
                read_features(readout, state, batch, positions).float()
                for state in states
            ]
            for auxiliary in getattr(model, "puzuo_auxiliaries", ()):
                aux = backbone_adapter(auxiliary.config.model_type)
                state = aux.forward_hidden(auxiliary, batch)
                pooled.append(read_features(readout, state, batch, positions).float())
            return torch.cat(pooled, dim=-1)
        hidden = adapter.forward_hidden(model, batch)
    features = read_features(readout, hidden, batch, positions)
    return features.float()


def read_features(readout, hidden, batch, positions=None):
    mask, lengths = batch.mask.to(batch.device), batch.lengths.to(batch.device)
    if gather := getattr(readout, "read_questions", None):
        if positions is None:
            raise ValueError("joint readout requires one position per question")
        return gather(hidden, positions.to(hidden.device))
    if positions is not None:
        return readout.read_candidates(hidden, positions.to(hidden.device))
    if pool := getattr(readout, "pool_from_inputs", None):
        return pool(hidden, mask, lengths, batch.packed, batch.forward_args)
    return readout(hidden, mask, lengths, batch.packed)


def head_logits(
    head: Head | torch.Tensor | torch.nn.Module,
    features: torch.Tensor,
    *,
    candidate=False,
    counts: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(head, (torch.Tensor, torch.nn.Module)):
        if candidate:
            raise ValueError(
                "candidate scoring requires a decision head with an explicit candidate scorer"
            )
        if isinstance(head, torch.Tensor):
            return torch.nn.functional.linear(features, head)
        return head(features)
    return (
        head.score_candidates(features, counts)
        if candidate
        else head.score_questions(features, counts)
    )


def option_logits(
    head, features, *, candidate=False, rows=None, counts=None, kinds=None
):
    module = getattr(head, "module", None)
    if getattr(module, "task_scorers", None):
        width = rows.size(1) if rows is not None else head.output_rows
        return module.route(features, counts, kinds, width)
    logits = head_logits(head, features, candidate=candidate, counts=counts)
    return (
        logits.gather(1, rows.to(logits.device))
        if not candidate and rows is not None
        else logits
    )


def score_options(
    model,
    head,
    ids,
    mask,
    lengths,
    prefixes,
    device,
    *,
    attention,
    readout,
    positions=None,
    rows=None,
    counts=None,
    kinds=None,
    capture=None,
    towers=None,
    bf16_autocast=False,
    packed=None,
    stream_lengths=None,
    media=None,
):
    features = read_hidden(
        model,
        ids,
        mask,
        lengths,
        prefixes,
        device,
        attention=attention,
        bf16_autocast=bf16_autocast,
        packed=packed,
        readout=readout,
        positions=positions,
        layers=getattr(getattr(head, "module", None), "feature_layers", ()),
        network=getattr(getattr(head, "module", None), "token_graph", None),
        stream_lengths=stream_lengths,
        media=media,
        towers=towers,
    )
    if capture is not None:
        capture.append(features)
    return option_logits(
        head,
        features,
        candidate=positions is not None and reads_candidates(readout),
        rows=rows,
        counts=counts,
        kinds=kinds,
    )


def decision_logits(
    model,
    head,
    batch,
    device,
    *,
    attention="causal",
    bf16_autocast=False,
    packed=None,
    readout=None,
    features=None,
    capture=None,
    towers=None,
    decode=True,
):
    ids, mask, lengths, options, targets, rows, prefixes, positions = batch
    if features is None:
        logits = score_options(
            model,
            head,
            ids,
            mask,
            lengths,
            prefixes,
            device,
            attention=attention,
            readout=readout,
            positions=positions,
            rows=rows,
            counts=options,
            kinds=getattr(batch, "kinds", None),
            stream_lengths=getattr(batch, "stream_lengths", None),
            media=getattr(batch, "media", None),
            capture=capture,
            towers=towers,
            bf16_autocast=bf16_autocast,
            packed=packed,
        )
    else:
        features = features.to(device)
        if capture is not None:
            capture.append(features)
        logits = option_logits(
            head,
            features,
            candidate=reads_candidates(readout),
            rows=rows,
            counts=options,
            kinds=getattr(batch, "kinds", None),
        )
    if reads_candidates(readout):
        logits = torch.nn.functional.pad(
            logits, (0, targets.shape[1] - logits.shape[1])
        )
    elif rows is None:
        logits = logits[:, : targets.shape[1]]
    decoder = getattr(getattr(head, "module", None), "decoder", None)
    if decode and decoder is not None:
        logits = decoder(logits, batch.sequence_lengths)
    return logits, options.to(device, non_blocking=True), targets.to(device)
