"""Index prepared JSONL and material prefixes without retaining token lists."""

from array import array
from dataclasses import dataclass
import json
import os
from pathlib import Path

from ..core.readouts import reads_candidates, resolve_readout
from ..core.settings import ATTENTION_MODES
from ..core.tasks import option_count_is_valid, resolve_tasks
from ..recipe.configuration import file_sha256
from ..formats import PREPARED_FORMAT as PREPARED_FORMAT


def tokenizer_fingerprints(base):
    files = {
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "tokenizer.model",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
    }
    for directory in ("chat_templates", "additional_chat_templates"):
        files.update(
            path.relative_to(base).as_posix()
            for path in (base / directory).glob("*.jinja")
        )
    return {
        name: file_sha256(base / name)
        for name in sorted(files)
        if (base / name).is_file()
    }


def check_base(base, prepared):
    check_format(prepared, "prepared dataset metadata")
    if file_sha256(base / "config.json") != prepared["base_config_sha256"]:
        raise ValueError(
            f"{base / 'config.json'} differs from the checkpoint used to prepare the data"
        )
    saved = prepared.get("tokenizer_files_sha256")
    if not isinstance(saved, dict):
        raise ValueError("prepared tokenizer fingerprints are missing")
    actual = tokenizer_fingerprints(base)
    changed = [
        name
        for name in sorted(actual.keys() | saved.keys())
        if actual.get(name) != saved.get(name)
    ]
    if changed:
        raise ValueError(
            f"{base}: tokenizer files differ from the prepared data: {', '.join(changed)}"
        )


def common_token_prefix(inputs):
    if len(inputs) < 2:
        return 0
    first = inputs[0]
    length = min(map(len, inputs)) - 1
    for ids in inputs[1:]:
        for index in range(length):
            if first[index] != ids[index]:
                length = index
                break
    return length


@dataclass(frozen=True, slots=True)
class RowInfo:
    length: int
    kind: str
    stage: str | None
    material_id: int | None
    pair_length: int
    joint_group: tuple[int, int] | None = None
    shared_prefix_length: int = 0
    difficulty: float = 0.0


def file_identity(source):
    stat = os.fstat(source.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_at(source, offset):
    source.seek(offset)
    return json.loads(source.readline())


def expand_tokens(view, prefix):
    if "input_tail" in view:
        tail = view.pop("input_tail")
        view["input_ids"] = prefix + tail if tail else prefix


class PreparedRows:
    def __init__(self, path, identity, offsets, prefixes, metadata):
        self.path = path
        self.identity = identity
        self.offsets = offsets
        self.prefixes = prefixes
        self.metadata = metadata
        self.joint_units = None
        if metadata and metadata[0].joint_group is not None:
            groups = {}
            for index, row in enumerate(metadata):
                groups.setdefault(row.joint_group, []).append(index)
            self.joint_units = list(groups.values())

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        batch, prefixes = [], {}
        with self.path.open("rb") as source:
            if file_identity(source) != self.identity:
                raise ValueError(f"{self.path} changed after indexing")
            for index in indices:
                row = read_at(source, self.offsets[index])
                prefix_at = self.prefixes[index]
                if prefix_at:
                    if prefix_at not in prefixes:
                        prefixes[prefix_at] = read_at(source, prefix_at)[
                            "shared_input_ids"
                        ]
                    prefix = prefixes[prefix_at]
                    expand_tokens(row, prefix)
                    if "choice_pair" in row:
                        expand_tokens(row["choice_pair"], prefix)
                batch.append(row)
        return batch


def matching_header(header):
    return {key: value for key, value in header.items() if key != "preparation"}


def check_format(header, source):
    if not isinstance(header, dict) or header.get("format") != PREPARED_FORMAT:
        raise ValueError(f"{source}: expected {PREPARED_FORMAT}")


def validate_header(header, tasks):
    if not isinstance(header.get("readout"), str) or not header["readout"]:
        raise ValueError("prepared data must record its readout")
    labels, initial = header["label_ids"], header["init_label_ids"]
    width, groups = len(labels), header["head_rows"]
    if (
        not width
        or any(type(token) is not int or token < 0 for token in labels + initial)
        or len(set(labels)) != width
        or len(initial) not in (0, width)
        or not groups
        or header["attention"] not in ATTENTION_MODES
    ):
        raise ValueError("invalid prepared head or attention mode")
    for kind, rows in groups.items():
        if (
            not option_count_is_valid(tasks[kind], len(rows))
            or any(type(row) is not int for row in rows)
            or len(set(rows)) != len(rows)
        ):
            raise ValueError(f"invalid prepared rows for {kind}")
    if set().union(*groups.values()) != set(range(width)):
        raise ValueError("prepared head rows must cover every answer token")


def view_length(view, prefix_size, attention):
    if "input_tail" in view:
        if not prefix_size or "input_ids" in view:
            raise ValueError("a compact row needs a shared prefix and one input tail")
        tokens, length = view["input_tail"], prefix_size
    else:
        tokens, length = view["input_ids"], 0
    if not isinstance(tokens, list) or (
        not tokens and not ("joint_chunk" in view and length)
    ):
        raise ValueError("expected nonempty token IDs")
    length += len(tokens)
    if "stream_lengths" in view:
        sizes = view["stream_lengths"]
        if (
            not isinstance(sizes, list)
            or any(type(n) is not int or n < 0 for n in sizes)
            or sizes.count(0) > len(view.get("media", {}))
            or sum(sizes) != length
        ):
            raise ValueError("invalid network stream lengths")
    prefix = view.get("prefix_length", 0)
    if type(prefix) is not int or (
        prefix != 0
        if attention in ("causal", "bidirectional")
        else not 0 < prefix < length
    ):
        raise ValueError("invalid prepared attention boundary")
    return length


def row_info(row, prefix_size, header, tasks, candidate):
    kind, count = row["type"], row["num_options"]
    label = row["target"]
    task = tasks.get(kind)
    if getattr(task, "output_kind", None) == "scalar":
        import math

        if type(label) is not float or not math.isfinite(label):
            raise ValueError("invalid prepared scalar")
        targets = [0]
    else:
        targets = label if isinstance(label, list) else [label]
    if (
        task is None
        or not option_count_is_valid(task, count)
        or count > len(header["head_rows"][kind])
        or (not targets and not getattr(task, "allow_empty", False))
        or (
            (not task.accepts_multiple_targets or task.ordered)
            and isinstance(label, list)
        )
        or any(type(target) is not int or not 0 <= target < count for target in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("invalid prepared decision")
    if "origin" in row or "option_keys" in row:
        origin, keys = row.get("origin"), row.get("option_keys")
        if (
            not isinstance(origin, dict)
            or origin.keys() != {"line", "question_id", "candidate_id"}
            or type(origin["line"]) is not int
            or origin["line"] < 1
            or not isinstance(origin.get("question_id"), str)
            or (
                origin.get("candidate_id") is not None
                and not isinstance(origin["candidate_id"], str)
            )
            or not isinstance(keys, list)
            or len(keys) != count
            or any(not isinstance(key, str) for key in keys)
            or len(set(keys)) != count
        ):
            raise ValueError("invalid prepared question provenance or option keys")
    length = view_length(row, prefix_size, header["attention"])
    validate_candidate_positions(row, length, count, candidate)
    pair_length = 0
    if (pair := row.get("choice_pair")) is not None:
        mapping = pair["original_to_paired"]
        if (
            not task.consistency
            or count < 2
            or any(type(i) is not int for i in mapping)
            or sorted(mapping) != list(range(count))
            or mapping == list(range(count))
        ):
            raise ValueError("invalid choice permutation")
        pair_length = view_length(pair, prefix_size, header["attention"])
        validate_candidate_positions(pair, pair_length, count, candidate)
    joint_group = None
    if ("joint_chunk" in row) != (header.get("question_layout") == "joint"):
        raise ValueError("prepared question layout differs from its header")
    if "joint_chunk" in row:
        position, chunk = row.get("question_position"), row.get("joint_chunk")
        if (
            type(position) is not int
            or not 0 <= position < length
            or type(chunk) is not int
            or chunk < 0
        ):
            raise ValueError("invalid joint question position or chunk")
        joint_group = (row["origin"]["line"], chunk)
    shared = row.get("prefix_length", 0)
    if header["attention"] == "causal" and "input_tail" in row:
        shared = prefix_size
    return RowInfo(
        length,
        kind,
        row.get("stage"),
        row.get("material_id"),
        pair_length,
        joint_group,
        shared,
        row.get("difficulty", 0.0),
    )


def validate_candidate_positions(view, length, count, required):
    if not required:
        if "candidate_positions" in view:
            raise ValueError("unexpected candidate positions for the prepared readout")
        return
    positions = view.get("candidate_positions")
    if (
        not isinstance(positions, list)
        or len(positions) != count
        or any(
            type(position) is not int or not 0 <= position < length
            for position in positions
        )
        or len(set(positions)) != count
    ):
        raise ValueError("expected one distinct in-range token position per candidate")


def read_prepared(path, expected=None):
    path = Path(path)
    offsets, prefixes, metadata = array("Q"), array("Q"), []
    with path.open("rb") as source:
        identity = file_identity(source)
        header = json.loads(source.readline())
        check_format(header, path)
        tasks = resolve_tasks(header["head_rows"])
        validate_header(header, tasks)
        candidate = reads_candidates(
            resolve_readout(header["readout"], options=header.get("readout_options"))
        )
        if expected is not None and matching_header(header) != matching_header(
            expected
        ):
            raise ValueError(
                f"{path}: tokenizer or decision template differs from training"
            )
        prefix_at = prefix_size = 0
        line_number = 1
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            line_number += 1
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if "shared_input_ids" in row:
                    tokens = row["shared_input_ids"]
                    if (
                        set(row) != {"shared_input_ids"}
                        or not isinstance(tokens, list)
                        or not tokens
                    ):
                        raise ValueError("invalid shared prefix record")
                    prefix_at, prefix_size = offset, len(tokens)
                    continue
                metadata.append(row_info(row, prefix_size, header, tasks, candidate))
                offsets.append(offset)
                uses_prefix = "input_tail" in row or "input_tail" in (
                    row.get("choice_pair") or {}
                )
                prefixes.append(prefix_at if uses_prefix else 0)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
        if file_identity(source) != identity:
            raise ValueError(f"{path} changed while indexing")
    if not offsets:
        raise ValueError(f"{path}: expected at least one prepared decision")
    return header, PreparedRows(path, identity, offsets, prefixes, metadata)
