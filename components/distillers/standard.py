"""Temperature-scaled online or offline supervision from aligned teacher outputs."""

import math


class Knowledge:
    """Distill categorical or independent logits, scalar outputs and optional hidden features."""

    interface_version = 1
    parameters = {
        "teachers": {"type": "array", "items": {"type": "object"}, "minItems": 1},
        "temperature": {"type": "number", "exclusiveMinimum": 0, "default": 2.0},
        "weight": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
        "hidden_weight": {"type": "number", "minimum": 0, "default": 0.0},
        "cache": {"type": "boolean", "default": True},
    }

    def validate(self, options):
        for item in options.get("teachers", []):
            weight = item.get("weight", 1.0)
            if (
                item.keys() - {"path", "weight"}
                or not isinstance(item.get("path"), str)
                or not item["path"].strip()
                or type(weight) not in (int, float)
                or not math.isfinite(weight)
                or weight <= 0
            ):
                raise ValueError(
                    "each distillation teacher needs an export path and optional positive weight"
                )

    def validate_plan(self, plan, training, options):
        from pathlib import Path
        from transformers import AutoTokenizer
        from puzuo.artifacts.deployment import CONFIG_FILE, INTEGRITY_FILE

        if options.get("teachers") and training["trainable"] == "head":
            raise ValueError(
                "online distillation needs token inputs. Use offline teacher_logits with frozen features."
            )
        for teacher in options.get("teachers", []):
            path = Path(teacher["path"])
            if not all(
                (path / name).is_file() for name in (CONFIG_FILE, INTEGRITY_FILE)
            ):
                raise ValueError(
                    f"distillation.teachers expects an exported Puzuo model at {path}"
                )
            tokenizer = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=False
            )
            if tokenizer.get_vocab() != plan.template.tokenizer.get_vocab():
                raise ValueError(
                    "teacher token IDs differ from student. Use offline teacher_logits."
                )

    def validate_rows(self, rows, options):
        if not options.get("teachers"):
            for row in rows:
                if "teacher_logits" not in row:
                    raise ValueError(
                        "distillation without teachers needs teacher_logits for every question"
                    )
                if options.get("hidden_weight") and "teacher_hidden" not in row:
                    raise ValueError(
                        "offline distillation with hidden_weight needs teacher_hidden for every question"
                    )

    def compute(self, logits, features, counts, kinds, teacher, hidden, options):
        import torch
        from torch.nn import functional as F
        from puzuo.training.losses import active_columns
        from puzuo.core.tasks import resolve_task

        temp = options["temperature"]
        output = logits.new_zeros(len(counts))
        for kind in dict.fromkeys(kinds):
            idx = [i for i, value in enumerate(kinds) if value == kind]
            mode = getattr(resolve_task(kind), "output_kind", "categorical")
            active = active_columns(logits[idx], counts[idx])
            pred = logits[idx] / temp
            ref = teacher[idx] / temp
            if mode == "scalar":
                loss = (logits[idx, 0] - teacher[idx, 0]).square()
            elif mode == "multilabel":
                prob = ref.sigmoid()
                bce = F.binary_cross_entropy_with_logits
                kl = bce(pred, prob, reduction="none") - bce(
                    ref, prob, reduction="none"
                )
                loss = kl.masked_fill(~active, 0).sum(-1) / counts[idx] * temp**2
            else:
                logp = (
                    pred.masked_fill(~active, -torch.inf)
                    .log_softmax(-1)
                    .masked_fill(~active, 0)
                )
                logq = ref.masked_fill(~active, -torch.inf).log_softmax(-1)
                loss = (logq.exp() * (logq.masked_fill(~active, 0) - logp)).sum(
                    -1
                ) * temp**2
            output[idx] = loss
        if options["hidden_weight"]:
            if hidden is None or hidden.shape != features.shape or hidden.ndim != 2:
                raise ValueError(
                    "hidden distillation needs equal-width teacher and student question features"
                )
            output = output + options["hidden_weight"] * F.mse_loss(
                features, hidden, reduction="none"
            ).mean(-1)
        return output


COMPONENTS = {"kl": Knowledge}
