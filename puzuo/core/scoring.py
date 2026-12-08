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
):
    readout = resolve_readout("question-last") if readout is None else readout
    if packed is not None and not supports_packed(readout):
        raise ValueError("this readout does not support packed input")
    batch = BackboneBatch(ids, mask, lengths, prefixes, device, attention, packed)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_autocast):
        hidden = backbone_adapter(model.config.model_type).forward_hidden(model, batch)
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


def option_logits(head, features, *, candidate=False, rows=None, counts=None):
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
    bf16_autocast=False,
    packed=None,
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
    )
    return option_logits(
        head,
        features,
        candidate=positions is not None and reads_candidates(readout),
        rows=rows,
        counts=counts,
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
            bf16_autocast=bf16_autocast,
            packed=packed,
        )
    else:
        logits = option_logits(
            head,
            features.to(device),
            candidate=reads_candidates(readout),
            rows=rows,
            counts=options,
        )
    if reads_candidates(readout):
        logits = torch.nn.functional.pad(
            logits, (0, targets.shape[1] - logits.shape[1])
        )
    elif rows is None:
        logits = logits[:, : targets.shape[1]]
    return logits, options.to(device, non_blocking=True), targets.to(device)
