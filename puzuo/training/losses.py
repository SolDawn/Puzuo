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
