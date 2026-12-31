"""Component learning rates, staged updates and checkpointed optimizer-step state."""

import math
import re
import torch


def matches(selector, name):
    from ..core.adaptation import layer_index

    block = re.fullmatch(r"backbone\.layers\.(\d+)(?:-(\d+))?", selector)
    if block:
        index = layer_index(name)
        return (
            name.startswith("backbone.")
            and index is not None
            and int(block[1]) <= index <= int(block[2] or block[1])
        )
    if selector in ("projector", "fusion", "decoder"):
        selector = "head." + selector
    if selector.startswith("heads."):
        selector = "head.branches." + selector[6:]
    return name == selector or name.startswith(selector + ".")


def component_groups(groups, model, rules):
    names = {id(param): name for name, param in model.named_parameters()}
    seen = set()
    result = []
    for group in groups:
        split: dict[str, list] = {}
        for param in group["params"]:
            name = names[id(param)]
            hits = [k for k in rules if matches(k, name)]
            seen.update(hits)
            selected = max(hits, key=len, default="")
            if sum(len(k) == len(selected) for k in hits) > 1:
                raise ValueError(f"ambiguous parameter_groups for {name}: {hits}")
            split.setdefault(selected, []).append(param)
        for key, params in split.items():
            rule = rules.get(key, {})
            if not rule.get("trainable", True):
                for p in params:
                    p.requires_grad_(False)
                continue
            entry = {**group, "params": params}
            if key:
                entry.update(
                    name=f"{group['name']}/{key}",
                    lr=rule.get("learning_rate", group["lr"]),
                )
                entry.update(
                    {
                        k: rule[k]
                        for k in ("start_step", "end_step", "weight_decay")
                        if k in rule
                    }
                )
            result.append(entry)
    if missing := rules.keys() - seen:
        raise ValueError(
            f"parameter_groups matched no trainable parameters: {sorted(missing)}. Check tuner targets and module names."
        )
    if not result:
        raise ValueError("parameter_groups froze all trainable parameters")
    return result


def apply_stages(groups, step):
    active = False
    for group in groups:
        if group.get("start_step", 1) <= step <= group.get("end_step", step):
            active = True
        else:
            for p in group["params"]:
                p.grad = None
    if not active:
        raise ValueError(f"no active parameter_groups at step {step}")


@torch.no_grad()
def update_averages(model, progress, config, step):
    for kind, key in (("ema", "ema_decay"), ("swa", "swa_start")):
        if key not in config or (kind == "swa" and step < config[key]):
            continue
        if progress.averages is None:
            progress.averages = {}
        count = step - config.get("swa_start", 1) + 1
        rate = 1 - config[key] if kind == "ema" else 1 / count
        avg = progress.averages.setdefault(kind, {})
        for name, p in model.named_parameters():
            if p.requires_grad:
                value = p.detach().to(device="cpu", dtype=torch.float32, copy=True)
                if name in avg:
                    avg[name].lerp_(value, rate)
                else:
                    avg[name] = value


class TaskGradients:
    """Accumulate by task across the entire optimizer step, including batch size one."""

    def __init__(self, params, mode, state, routes=None):
        from ..core.tasks import task_names

        self.names = task_names()
        self.params = params
        self.routes = routes or {}
        self.views: dict[str, set[str]] = {}
        self.mode = mode
        self.state = state
        self.grads: dict[str, dict[int, torch.Tensor]] = {}
        self.losses: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}

    def backward(self, batch, scale):
        names = self.names
        terms = batch.task_terms
        if self.routes:
            # Pointwise questions can route through another task's binary head.
            for task, view in zip(
                batch.original_tasks.tolist(), batch.main.kinds, strict=True
            ):
                self.views.setdefault(names[task], set()).add(view)
        for i, (kind, term) in enumerate(terms.items()):
            key = names[kind]
            grad = torch.autograd.grad(
                term * scale,
                self.params,
                allow_unused=True,
                retain_graph=i + 1 < len(terms),
            )
            row = self.grads.setdefault(key, {})
            for j, g in enumerate(grad):
                if g is not None:
                    row[j] = g if j not in row else row[j] + g
            self.losses[key] = (
                self.losses.get(key, term.detach().new_zeros(())) + term.detach()
            )
            self.counts[key] = self.counts.get(key, 0) + int(
                (batch.original_tasks == kind).sum()
            )
        del batch.task_terms

    def finish(self):
        if self.mode == "pcgrad":
            # index_copy can produce explicit zeros for another branch. Route
            # membership, not gradient magnitude, determines the shared subspace.
            excluded = {
                kind: {
                    i for i, owners in self.routes.items() if owners.isdisjoint(views)
                }
                for kind, views in self.views.items()
            }
            # Sequential projections depend on task order. Match the order of a
            # single batch even when microbatches introduce tasks in reverse.
            ordered = {k: self.grads[k] for k in self.names if k in self.grads}
            self.state["conflicting_pairs"] = project(ordered, self.params, excluded)
            return
        terms = {k: v / self.counts[k] for k, v in self.losses.items()}
        weights = adaptive_weights(self.grads, terms, self.mode, self.state)
        for kind, items in self.grads.items():
            for index, g in items.items():
                accumulate(self.params[index], g * weights[kind])


def accumulate(param, g):
    if param.grad is None:
        param.grad = g
    else:
        param.grad.add_(g)


def project(grads, params, excluded=None):
    # Keep task-private parameters out of the projection subspace.
    conflicts = 0
    for kind, items in grads.items():
        adjusted = dict(items)
        for other, ref in grads.items():
            shared = items.keys() & ref.keys()
            if excluded:
                shared -= excluded[kind] | excluded[other]
            if kind == other or not shared:
                continue
            dot = torch.stack([(adjusted[k] * ref[k]).sum() for k in shared]).sum()
            norm = torch.stack([ref[k].square().sum() for k in shared]).sum()
            if kind < other and dot < 0:
                conflicts += 1
            ratio = dot.clamp_max(0) / norm.clamp_min(1e-12)
            for k in shared:
                adjusted[k] = adjusted[k] - ratio * ref[k]
        for k, g in adjusted.items():
            accumulate(params[k], g)
    return conflicts


def adaptive_weights(grads, terms, mode, state):
    losses = {k: float(v.detach()) for k, v in terms.items()}
    if mode == "uncertainty":
        weights = {}
        for k, value in losses.items():
            logvar = state.get(k, 0.0)
            weights[k] = math.exp(-logvar)
            state[k] = min(8.0, max(-8.0, logvar - 0.01 * (1 - weights[k] * value)))
        return weights
    norms = {
        k: float(torch.stack([g.norm() for g in row.values()]).norm())
        for k, row in grads.items()
    }
    ratios = {
        k: v / max(1e-8, state.setdefault("initial:" + k, v)) for k, v in losses.items()
    }
    mean_ratio = max(1e-8, sum(ratios.values()) / len(ratios))
    weights = {k: state.get("weight:" + k, 1.0) for k in terms}
    mean = sum(norms[k] * w for k, w in weights.items()) / len(weights)
    for k, w in weights.items():
        target = mean * math.sqrt(max(0.0, ratios[k] / mean_ratio))
        weights[k] = max(
            0.01,
            w - 0.01 * norms[k] * ((w * norms[k] > target) - (w * norms[k] < target)),
        )
    factor = len(weights) / sum(weights.values())
    for k, w in weights.items():
        state["weight:" + k] = weights[k] = w * factor
    return weights
