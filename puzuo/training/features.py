"""Reusable frozen-backbone readouts, indexed by prepared row and choice view."""

from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import local
from weakref import finalize

import torch
import torch.distributed as dist

from ..cache import cache_root
from ..core.structure import layer_width
from ..core.readouts import reads_candidates
from ..core.scoring import read_hidden
from ..recipe.fingerprints import stage_components
from ..core.settings import DEFAULT_FORWARD_TOKEN_BUDGET
from .batching import collate_training
from .sampling import training_batches


def feature_path(saved, plan, rows, backend, amp, device, schedule, split):
    # The prepared header contains the selected Head. Hash the actual indexed rows separately.
    digest = hashlib.sha256()
    with rows.path.open("rb") as stream:
        stream.readline()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    identity = {
        "rows": digest.hexdigest(),
        "source": saved["data"][split]["sha256"],
        "base": {
            k: saved["base"][k] for k in ("weights", "config_sha256", "tokenizer")
        },
        "template": plan.spec["body"],
        "data_components": plan.spec["data_components"],
        "layout": plan.spec.get("question_layout", "independent"),
        "attention": plan.template.attention,
        "readout": plan.spec["components"]["readout"],
        "auxiliary_weights": saved.get("auxiliary_weights"),
        "layers": plan.spec["components"]["head"].get("graph", {}).get("layers"),
        "preparation": saved["preparation"],
        "extraction_components": stage_components(plan.spec, "features"),
        "gpu_capability": torch.cuda.get_device_capability(device)
        if device.type == "cuda"
        else None,
        "extraction_schedule": schedule,
        "runtime": saved["training_runtime"],
        "backend": backend,
        "amp": amp,
        "device": device.type,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return cache_root() / "features" / (key + ".sqlite3")


class _Reader(local):
    """One immutable SQLite handle per worker, never serialized with the dataset."""

    def __init__(self):
        self.pid = None

    def open(self, path):
        if self.pid != os.getpid():
            db = sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
            )
            db.execute("PRAGMA mmap_size=67108864")
            self.db = db
            self.pid = os.getpid()
            finalize(self, db.close)
        return self.db


class FeatureRows:
    def __init__(self, rows, path, width, candidates):
        self.rows, self.path, self.width, self.candidates = (
            rows,
            path,
            width,
            candidates,
        )
        self.metadata, self.joint_units = rows.metadata, rows.joint_units
        self._reader = None

    def __getstate__(self):
        return {**self.__dict__, "_reader": None}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        indices = list(indices)
        rows = []
        if self._reader is None:
            self._reader = _Reader()
        db = self._reader.open(self.path)
        # Keep each query below SQLite's historical 999 bind-parameter limit.
        unique = list(dict.fromkeys(indices))
        found: dict[int, dict[int, tuple[str, bytes]]] = {}
        for start in range(0, len(unique), 900):
            keys = unique[start : start + 900]
            placeholders = ",".join("?" for _ in keys)
            query = f"SELECT idx, paired, metadata, value FROM features WHERE idx IN ({placeholders})"
            for idx, paired, metadata, blob in db.execute(query, keys):
                found.setdefault(idx, {})[paired] = metadata, blob
        for idx in indices:
            entries = found.get(idx, {})
            if not entries or entries.keys() != (
                {0, 1} if self.metadata[idx].pair_length else {0}
            ):
                raise ValueError(f"incomplete feature cache at row {idx}: {self.path}")
            row = {}
            for paired, (metadata, blob) in entries.items():
                feature = torch.frombuffer(bytearray(blob), dtype=torch.float32)
                view = json.loads(metadata)
                view["feature"] = (
                    feature.view(-1, self.width)
                    if self.candidates
                    else feature.view(self.width)
                )
                if paired:
                    row["choice_pair"] = view
                else:
                    row.update(view)
            rows.append(row)
        return rows


@torch.no_grad()
def extract_features(path, rows, model, plan, device, amp, settings, *, schedule=None):
    template = plan.template
    candidates = reads_candidates(template.readout_impl)
    # A stable extraction schedule allows changes to training batch size or seed to reuse features.
    if schedule is None:
        schedule = training_batches(rows, settings, 0, 0, 1)
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE features (idx INTEGER, paired INTEGER, metadata TEXT, value BLOB, PRIMARY KEY(idx, paired)) WITHOUT ROWID"
        )
        for indices in schedule:
            items = rows.__getitems__(indices)
            batch = collate_training(
                items,
                template.tokenizer.pad_token_id,
                plan.head_rows,
                with_pairs=True,
                tasks=template.view_tasks,
                attention=template.attention,
                shared_prefix_limit=settings["shared_prefix_max_tokens"]
                if settings["shared_prefix_training"]
                else None,
            )
            views = [(False, indices, batch.main, batch.packed)]
            if batch.paired is not None:
                views.append(
                    (
                        True,
                        [indices[i] for i in batch.paired_indices.tolist()],
                        batch.paired,
                        batch.packed_paired,
                    )
                )
            for paired, row_indices, data, packed in views:
                ids, mask, lengths, counts, _, _, prefixes, positions = data
                if candidates:
                    # Online collation gathers token zero for padded candidate positions.
                    positions = torch.nn.functional.pad(positions, (0, 1))
                features = read_hidden(
                    model,
                    ids,
                    mask,
                    lengths,
                    prefixes,
                    device,
                    attention=template.attention,
                    readout=template.readout_impl,
                    layers=plan.spec["components"]["head"]
                    .get("graph", {})
                    .get("layers"),
                    positions=positions,
                    packed=packed,
                    bf16_autocast=amp,
                ).cpu()
                records = []
                source = (
                    (item["choice_pair"] for item in items if "choice_pair" in item)
                    if paired
                    else items
                )
                for idx, item, vector, count in zip(
                    row_indices, source, features, counts, strict=True
                ):
                    value = (
                        torch.cat((vector[:count], vector[-1:]))
                        if candidates
                        else vector
                    )
                    keys = (
                        "type",
                        "num_options",
                        "target",
                        "weight",
                        "difficulty",
                        "teacher_logits",
                        "teacher_hidden",
                        "origin",
                        "option_keys",
                        "original_type",
                        "stage",
                        "joint_chunk",
                        "original_to_paired",
                    )
                    metadata = {key: item[key] for key in keys if key in item}
                    metadata["input_length"] = len(item["input_ids"])
                    records.append(
                        (
                            idx,
                            paired,
                            json.dumps(metadata),
                            value.contiguous().numpy().tobytes(),
                        )
                    )
                db.executemany("INSERT INTO features VALUES (?, ?, ?, ?)", records)
        db.commit()


def publish_features(entry, path):
    try:
        os.link(entry, path)
    except FileExistsError:
        pass  # Another trainer published the same complete extraction.


def parallel_features(path, rows, plan, amp, settings, distributed, load):
    rank, world = distributed.rank, distributed.world
    with ExitStack() as cleanup:
        pending = None

        def prepare():
            nonlocal pending
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                pending = cleanup.enter_context(
                    TemporaryDirectory(dir=path.parent, prefix=".extract-")
                )

        distributed.on_primary(prepare)
        pending = distributed.broadcast([pending])
        if pending is None:
            return True
        directory = Path(pending)
        schedule = training_batches(rows, settings, 0, 0, 1)
        workers = min(world, len(schedule))
        if rank == 0 and workers > 1:
            print(f"Extracting frozen readout features on {workers} GPUs", flush=True)
        local = schedule[rank::world]
        error = None
        try:
            if local:
                extract_features(
                    directory / f"{rank}.sqlite3",
                    rows,
                    load().eval(),
                    plan,
                    distributed.device,
                    amp,
                    settings,
                    schedule=local,
                )
        except Exception as exc:
            error = f"rank {rank}: {exc}"
        errors: list[str | None] = [None] * world
        dist.all_gather_object(errors, error)
        if failures := [message for message in errors if message is not None]:
            raise RuntimeError("feature extraction failed: " + "; ".join(failures))

        def merge():
            first = directory / "0.sqlite3"
            if workers > 1:
                with closing(sqlite3.connect(first)) as db:
                    for other in range(1, workers):
                        db.execute(
                            "ATTACH DATABASE ? AS part",
                            (str(directory / f"{other}.sqlite3"),),
                        )
                        db.execute("INSERT INTO features SELECT * FROM part.features")
                        db.commit()
                        db.execute("DETACH DATABASE part")
            publish_features(first, path)

        distributed.on_primary(merge)
    return False


def frozen_rows(saved, plan, rows, backend, amp, distributed, load, *, split="train"):
    device = distributed.device
    config = saved["training"]
    settings = {
        "batch_size": 4,
        "max_batch_tokens": min(
            DEFAULT_FORWARD_TOKEN_BUDGET,
            config.get("max_batch_tokens", DEFAULT_FORWARD_TOKEN_BUDGET),
        ),
        "shared_prefix_training": split == "train" and config["shared_prefix_training"],
        "shared_prefix_max_tokens": config["shared_prefix_max_tokens"],
        "attention_backend": config["attention_backend"],
    }
    path = feature_path(saved, plan, rows, backend, amp, device, settings, split)
    if (
        distributed.world > 1
        and int(os.environ.get("LOCAL_WORLD_SIZE", "0")) == distributed.world
    ):
        paths: list[str | None] = [None] * distributed.world
        dist.all_gather_object(paths, str(path))
        if len(set(paths)) == 1:
            reused = parallel_features(
                path, rows, plan, amp, settings, distributed, load
            )
            return FeatureRows(
                rows,
                path,
                layer_width(plan.spec, plan.backbone_config.hidden_size),
                reads_candidates(plan.template.readout_impl),
            ), reused
    reused = path.is_file()

    def publish():
        if path.is_file():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".extract-") as pending:
            entry = Path(pending) / "features.sqlite3"
            extract_features(entry, rows, load().eval(), plan, device, amp, settings)
            publish_features(entry, path)

    if distributed.world == 1:
        publish()
    else:
        distributed.on_primary(publish)
        if split == "train" and distributed.rank != 0:
            publish()  # Training ranks may have independent node-local caches.
    return FeatureRows(
        rows,
        path,
        layer_width(plan.spec, plan.backbone_config.hidden_size),
        reads_candidates(plan.template.readout_impl),
    ), reused
