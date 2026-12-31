"""Training losses and masks for active answer labels."""

import torch


def mask_inactive(logits, options):
    mask = (
        torch.arange(logits.shape[-1], device=logits.device)[None, :]
        >= options[:, None]
    )
    return logits.masked_fill(mask, -torch.inf)


def decision_nll(logits, options, targets):
    """Negative log probability assigned to the set of accepted answers."""
    active = mask_inactive(logits, options)
    correct = active.masked_fill(~targets, -torch.inf)
    return active.logsumexp(dim=-1) - correct.logsumexp(dim=-1)


def ordinal_loss(logits, options, targets):
    """Ranked probability score over ordered boundaries, one value per question."""
    probabilities = mask_inactive(logits, options).softmax(dim=-1)
    boundaries = (
        torch.arange(logits.shape[-1], device=logits.device)[None, :]
        < options[:, None] - 1
    )
    distance = (probabilities.cumsum(-1) - targets.float().cumsum(-1)).square()
    return distance.masked_fill(~boundaries, 0).sum(dim=-1) / (options - 1).clamp_min(1)


def choice_consistency_loss(logits, paired_logits, options, original_to_paired):
    """Jensen–Shannon divergence after putting the second view in original option order."""
    first = mask_inactive(logits, options).softmax(dim=-1)
    second = (
        mask_inactive(paired_logits, options)
        .softmax(dim=-1)
        .gather(1, original_to_paired)
    )
    second = second.masked_fill(
        torch.arange(second.shape[-1], device=second.device)[None, :]
        >= options[:, None],
        0,
    )
    midpoint = (first + second) / 2
    log_midpoint = midpoint.clamp_min(1e-8).log()
    first_term = first * (first.clamp_min(1e-8).log() - log_midpoint)
    second_term = second * (second.clamp_min(1e-8).log() - log_midpoint)
    return (first_term + second_term).sum(dim=-1) / 2


def objectives(ordinal=0.0, consistency=0.0):
    """Compile once per model. Older snapshots store auxiliary weights in training."""
    from ..core.catalog import plugins, default_plugin

    selected = list(plugins("losses")) or [("nll", default_plugin("losses", "nll"), {})]
    scopes = {getattr(factory, "scope", "question") for _, factory, _ in selected}
    for scope, name, weight in (
        ("ordered", "ordinal", ordinal),
        ("paired", "consistency", consistency),
    ):
        if weight and scope not in scopes:
            selected.append((name, default_plugin("losses", name), {"weight": weight}))
    return [
        (
            name,
            factory,
            getattr(factory, "scope", "question"),
            opts.pop("weight", 1.0),
            opts,
        )
        for name, factory, opts in selected
        if not opts.get("_task_only")
    ]


def task_objectives(routes):
    from ..core.catalog import implementation
    from ..core.tasks import task_names

    return {
        task_names().index(kind): [
            (implementation("losses", part["name"]), part["weight"], part["options"])
            for part in terms
        ]
        for kind, terms in (routes or {}).items()
    }


def routed_primary(routes, batch, primary, base, logits, counts, targets):
    for task_id, terms in routes.items():
        idx = (batch.original_tasks == task_id).nonzero().flatten().to(logits.device)
        if not idx.numel():
            continue
        losses = torch.zeros_like(base[idx])
        for factory, weight, options in terms:
            values = factory.compute(
                base[idx], logits[idx], counts[idx], targets[idx], options
            )
            if not isinstance(values, torch.Tensor) or values.shape != losses.shape:
                raise ValueError("task loss must return one loss per question")
            losses = losses + values * weight
        primary = primary.index_copy(0, idx, losses)
    return primary


def weighted_objective(
    terms,
    batch,
    score,
    base,
    logits,
    counts,
    targets,
    weights,
    routes=None,
    embeddings=None,
    retrieval=None,
):
    """Apply each term independently to the same task losses. Report primary losses by task."""
    primary = torch.zeros_like(base)
    extra = torch.zeros_like(base)
    paired = None
    for name, factory, scope, weight, params in terms:
        idx: torch.Tensor | slice = slice(None)
        kwargs = {}
        if scope == "embedding":
            kwargs = {"embeddings": embeddings, "classes": batch.classes}
            idx = torch.arange(len(base), device=base.device)
        elif scope == "retrieval":
            kwargs = {"pairs": retrieval.get(params)}
            idx = torch.arange(len(base), device=base.device)
        elif scope == "ordered":
            if not batch.scores.numel():
                continue
            idx = batch.scores.to(logits.device)
        elif scope == "paired":
            if batch.paired is None:
                continue
            if paired is None:
                paired = score(
                    batch.paired, batch.packed_paired, batch.paired_features
                )[0]
            idx = batch.paired_indices.to(logits.device)
            kwargs = {
                "paired": paired,
                "alignment": batch.paired_order.to(logits.device),
            }
        values = factory.compute(
            base[idx], logits[idx], counts[idx], targets[idx], params, **kwargs
        )
        if not isinstance(values, torch.Tensor) or values.shape != base[idx].shape:
            raise ValueError(f"losses/{name}.compute must return one loss per question")
        if scope == "question":
            primary = primary + values * weight
        else:
            assert isinstance(idx, torch.Tensor)
            extra = extra.index_add(0, idx, values.to(base.dtype) * weight)
    if routes:
        primary = routed_primary(routes, batch, primary, base, logits, counts, targets)
    total = primary + extra
    weighted = total if weights is None else total * weights
    if getattr(batch, "dynamic", False):
        batch.task_terms = {
            int(k): weighted[batch.original_tasks.to(weighted.device) == k].sum()
            for k in batch.original_tasks.unique().tolist()
        }
    return weighted.sum(), primary


def active_columns(logits, counts):
    return (
        torch.arange(logits.shape[-1], device=logits.device)[None, :] < counts[:, None]
    )


def binary_loss(logits, counts, targets, positive_weight=1.0):
    active = active_columns(logits, counts)
    values = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.masked_fill(~active, 0),
        targets.float(),
        pos_weight=logits.new_tensor(positive_weight),
        reduction="none",
    )
    return values.masked_fill(~active, 0).sum(-1) / counts


def pairwise_loss(logits, counts, targets, margin=None):
    active = active_columns(logits, counts)
    pos = targets.bool() & active
    neg = (~pos) & active
    valid = pos[:, :, None] & neg[:, None, :]
    delta = logits[:, None, :] - logits[:, :, None]
    values = (
        torch.nn.functional.softplus(delta)
        if margin is None
        else (delta + margin).relu()
    )
    return values.masked_fill(~valid, 0).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
