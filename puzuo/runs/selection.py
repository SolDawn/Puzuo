"""Shared objectives for checkpoint selection, comparisons and sweep ranking."""

import math

METRICS = (
    "accuracy",
    "nll",
    "brier",
    "ece",
    "f1",
    "precision",
    "recall",
    "weighted_f1",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "macro_precision",
    "macro_recall",
    "roc_auc",
    "pr_auc",
    "expected_level_mae",
    "mae",
    "mse",
    "rmse",
    "r2",
    "hamming_loss",
    "mrr",
    "ndcg",
)


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def objective(settings, tasks):
    """A bare metric is a macro average. Optional weights select a subset."""
    if not isinstance(settings, dict) or settings.keys() - {
        "metric",
        "mode",
        "weights",
    }:
        raise ValueError("best_model expects metric, mode and optional task weights")
    metric = settings.get("metric", "accuracy")
    if not isinstance(metric, str):
        raise ValueError("best_model.metric must be a metric name")
    task, _, field = metric.rpartition(".")
    from ..core.catalog import plugins

    directions = {
        name: getattr(plugin, "direction", "max")
        for name, plugin, _ in plugins("metrics")
    }
    if (
        field not in (*METRICS, *directions)
        or (task and task not in tasks)
        or metric.startswith(".")
    ):
        raise ValueError(
            f"unknown metric {metric!r}. Select a metric such as accuracy or choice.nll"
        )
    mode = settings.get(
        "mode",
        directions.get(
            field,
            "min"
            if field
            in (
                "nll",
                "brier",
                "expected_level_mae",
                "ece",
                "mae",
                "mse",
                "rmse",
                "hamming_loss",
            )
            else "max",
        ),
    )
    if mode not in ("min", "max"):
        raise ValueError("best_model.mode must be min or max")
    weights = settings.get("weights", {})
    if "weights" in settings and (
        task
        or not isinstance(weights, dict)
        or not weights
        or weights.keys() - set(tasks)
        or not all(map(positive, weights.values()))
    ):
        raise ValueError(
            "best_model.weights requires a global metric and positive weights for enabled tasks"
        )
    if field == "expected_level_mae" and (
        "score" not in tasks or task not in ("", "score") or weights.keys() - {"score"}
    ):
        raise ValueError("expected_level_mae requires the score task")
    return {"metric": metric, "mode": mode, "weights": weights}


def score(metrics, settings):
    task, _, field = settings["metric"].rpartition(".")
    weights = settings.get("weights") or {
        kind: 1
        for kind, row in metrics.items()
        if field in row and (not task or task == kind)
    }
    if not weights:
        raise ValueError(f"no observations for {settings['metric']}")
    total = 0.0
    for kind, weight in weights.items():
        value = metrics.get(kind, {}).get(field)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"missing or invalid {kind}.{field} in evaluation data")
        total += weight * value
    return total / sum(weights.values())


def configure_selection(training, tasks):
    if not {"best_model", "early_stopping"}.intersection(training):
        return
    training["best_model"] = objective(training.get("best_model", {}), tasks)
    if training["save_total_limit"] == 0:
        raise ValueError("best_model requires training.save_total_limit >= 1")
    if "early_stopping" in training:
        policy = training["early_stopping"]
        if not isinstance(policy, dict) or policy.keys() - {"patience", "min_delta"}:
            raise ValueError("early_stopping expects patience and optional min_delta")
        patience = policy.get("patience")
        delta = policy.get("min_delta", 0)
        if type(patience) is not int or patience < 1:
            raise ValueError(
                "early_stopping.patience must be a positive number of validation checks"
            )
        if type(delta) not in (int, float) or not math.isfinite(delta) or delta < 0:
            raise ValueError("early_stopping.min_delta must be finite and nonnegative")


def update_selection(training, previous, metrics, step):
    """Track the absolute best separately from the patience threshold."""
    target = training["best_model"]
    mode = 1 if target["mode"] == "max" else -1
    current = score(metrics, target)
    stop = training.get("early_stopping", {})
    improved = not previous or mode * (current - previous["value"]) > 0
    reset = not previous or mode * (current - previous["baseline"]) > stop.get(
        "min_delta", 0
    )
    stale = 0 if reset else previous["stale"] + 1
    return {
        **target,
        "step": step if improved else previous["step"],
        "value": current if improved else previous["value"],
        "baseline": current if reset else previous["baseline"],
        "stale": stale,
        "stopped": bool(stop and stale >= stop["patience"]),
    }
