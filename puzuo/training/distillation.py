"""Run teachers outside the trainable module tree, or use recorded per-question signals."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..cache import cache_root
from ..core.catalog import plugins, using_components
from ..core.scoring import decision_logits
from ..recipe.configuration import file_sha256


def cached_targets(path, device):
    import pickle

    try:
        signals = torch.load(path, map_location="cpu", weights_only=True)
    except (
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
        IndexError,
        OverflowError,
        KeyError,
    ) as exc:
        raise ValueError("unreadable teacher cache") from exc
    if (
        not isinstance(signals, tuple)
        or len(signals) != 2
        or any(
            not isinstance(x, torch.Tensor)
            or x.ndim not in (2, 3)
            or not x.numel()
            or not torch.isfinite(x).all()
            for x in signals
        )
        or signals[0].ndim != 2
        or signals[0].size(0) != signals[1].size(0)
    ):
        raise ValueError("invalid teacher cache dimensions or values")
    return tuple(t.to(device) for t in signals)


def selected(plan, header, config, device):
    for _, factory, options in plugins("distillers"):
        return Supervisor(factory, options, plan, header, config, device)
    return None


class Supervisor:
    def __init__(self, factory, options, plan, header, config, device):
        self.factory, self.options, self.device = factory, options, device
        self.teachers = []
        self.identity = []
        if options.get("teachers") and config["trainable"] == "head":
            raise ValueError(
                "online distillation requires token inputs. Provide offline teacher_logits for frozen feature training."
            )
        for item in options.get("teachers", []):
            path = Path(item["path"])
            digest = file_sha256(path / "integrity.json")
            self.identity.append(digest)
            self.teachers.append(
                Teacher(path, digest, plan, header, device, options["cache"])
            )

    def mix(self, total, batch, logits, features, counts, weights):
        signals = []
        if self.teachers:
            for teacher, item in zip(
                self.teachers, self.options["teachers"], strict=True
            ):
                targets, hidden = teacher.predict(batch.main)
                signals.append((targets, hidden, item.get("weight", 1.0)))
        else:
            if batch.teacher_logits is None:
                raise ValueError(
                    "distillation without teachers needs teacher_logits for every question"
                )
            hidden = batch.teacher_hidden
            signals.append(
                (
                    batch.teacher_logits.to(self.device),
                    None if hidden is None else hidden.to(self.device),
                    1.0,
                )
            )
        teacher_loss = torch.zeros_like(counts, dtype=logits.dtype)
        mass = sum(weight for _, _, weight in signals)
        for targets, hidden, weight in signals:
            values = self.factory.compute(
                logits,
                features,
                counts,
                batch.main.kinds,
                targets,
                hidden,
                self.options,
            )
            if values.shape != counts.shape:
                raise ValueError("distillation must return one loss per question")
            teacher_loss = teacher_loss + values * (weight / mass)
        if weights is not None:
            teacher_loss = teacher_loss * weights
        return total.lerp(teacher_loss.sum(), self.options["weight"])


class Teacher:
    def __init__(self, path, digest, plan, header, device, cache):
        self.path, self.device, self.cache = path, device, cache
        self.model = None
        self.key = json.dumps(
            [digest, header["spec_sha256"], str(device)], sort_keys=True
        ).encode()
        self.labels = plan.template.view_labels
        self.vocab = plan.template.tokenizer.get_vocab()
        self.joint = plan.template.joint
        self.candidate = plan.template.candidate_scoring
        self.sources = [i["source"] for i in plan.template.network_inputs]

    def cache_path(self, batch):
        digest = hashlib.sha256(self.key)
        digest.update(json.dumps(batch.kinds).encode())
        if batch.sequence_lengths:
            digest.update(json.dumps(batch.sequence_lengths).encode())
        if getattr(batch, "stream_lengths", None) is not None:
            digest.update(batch.stream_lengths.cpu().contiguous().numpy().tobytes())
        for i in (0, 2, 3, 5, 6, 7):
            tensor = batch[i]
            if tensor is not None:
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.cpu().contiguous().numpy().tobytes())
        return cache_root() / "teachers" / (digest.hexdigest() + ".pt")

    @torch.no_grad()
    def predict(self, batch):
        path = self.cache_path(batch) if self.cache else None
        if path is not None and path.is_file():
            return cached_targets(path, self.device)
        if self.model is None:
            from ..inference import DecisionModel

            # Teacher initialization must not advance dropout or sampling RNGs.
            with torch.random.fork_rng(
                devices=[self.device.index] if self.device.type == "cuda" else []
            ):
                self.model = DecisionModel(self.path, device=str(self.device))
            prompt = self.model.prompt
            if (
                prompt.tokenizer.get_vocab() != self.vocab
                or self.joint != prompt.joint
                or self.candidate != prompt.candidate_scoring
                or self.sources != [i["source"] for i in prompt.network_inputs]
            ):
                raise ValueError(
                    "teacher and student need identical token IDs, layout and scoring positions. Use offline teacher_logits for different tokenizers."
                )
            if any(prompt.view_labels.get(k) != v for k, v in self.labels.items()):
                raise ValueError(
                    "distillation teacher answer rows differ from the student"
                )
        model = self.model
        features: list[torch.Tensor] = []
        from .batching import DecisionBatch

        values = list(batch)
        if values[5] is not None:
            rows = torch.zeros_like(values[5])
            for i, kind in enumerate(batch.kinds):
                labels = self.labels[kind][: int(values[3][i])]
                rows[i, : len(labels)] = torch.tensor(
                    [model.prompt.row_of[key] for key in labels]
                )
            values[5] = rows
        inputs = DecisionBatch(values)
        inputs.kinds = batch.kinds
        inputs.sequence_lengths = batch.sequence_lengths
        inputs.stream_lengths = getattr(batch, "stream_lengths", None)
        with using_components(model._component_code):
            scores, _, _ = decision_logits(
                model.backbone,
                model.scorer,
                inputs,
                self.device,
                attention=model.prompt.attention,
                readout=model.readout,
                capture=features,
            )
        result = (scores.detach(), features[0].detach())
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / path.name
                torch.save(tuple(t.cpu() for t in result), staged)
                staged.replace(path)
        return result
