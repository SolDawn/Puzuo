"""Sequential prepared-data reader with bounded shuffle and deterministic rank assignment."""

from itertools import islice
import json
from pathlib import Path
import random

from ..core.readouts import reads_candidates, resolve_readout
from ..core.tasks import resolve_tasks
from ..data.prepared import (
    check_format,
    expand_tokens,
    file_identity,
    row_info,
    validate_header,
)


class StreamingRows:
    """One sequential validation pass retains only counts and task-level statistics."""

    joint_units = None

    def __init__(self, path, sampler, options):
        self.path = Path(path)
        self.sampler = sampler
        self.options = options
        with self.path.open("rb") as source:
            self.identity = file_identity(source)
            self.header = json.loads(source.readline())
        check_format(self.header, self.path)
        self.tasks = resolve_tasks(self.header["head_rows"])
        validate_header(self.header, self.tasks)
        self.candidate = reads_candidates(
            resolve_readout(
                self.header["readout"], options=self.header.get("readout_options")
            )
        )
        self.count = self.longest = 0
        self.has_pairs = False
        self.kinds = set()
        for info in self.read(validate=True):
            self.count += 1
            self.longest = max(info.length, self.longest)
            self.has_pairs |= bool(info.pair_length)
            self.kinds.add(info.kind)
        if not self.count:
            raise ValueError(f"{path}: expected at least one prepared decision")

    def __len__(self):
        return self.count

    def read(self, *, validate=False):
        with self.path.open("rb") as source:
            if file_identity(source) != self.identity:
                raise ValueError(f"{self.path} changed after preparation")
            next(source)
            prefix = []
            for line, raw in enumerate(source, 2):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if "shared_input_ids" in row:
                    prefix = row["shared_input_ids"]
                    if not isinstance(prefix, list) or not prefix or len(row) != 1:
                        raise ValueError(f"{self.path}:{line}: invalid shared prefix")
                elif validate:
                    if "joint_chunk" in row:
                        raise ValueError(
                            "streaming currently requires independent questions"
                        )
                    yield row_info(
                        row, len(prefix), self.header, self.tasks, self.candidate
                    )
                else:
                    expand_tokens(row, prefix)
                    if "choice_pair" in row:
                        expand_tokens(row["choice_pair"], prefix)
                    yield row
            if file_identity(source) != self.identity:
                raise ValueError(f"{self.path} changed during streaming")


class StreamBatches:
    """Every rank scans the same shuffled stream and consumes its assigned examples."""

    def __init__(self, rows, config, seed, rank, world):
        self.rows, self.seed, self.rank, self.world = rows, seed, rank, world
        size = config["batch_size"]
        if budget := config.get("max_batch_tokens"):
            size = min(size, max(1, budget // rows.longest))
        count = len(rows)
        groups = (count + size - 1) // size
        if world > 1 and groups % world and not config.get("keep_all_examples"):
            count = (groups // world) * world * size
        self.steps = (count + size * world - 1) // (size * world)
        if not self.steps or count < self.steps * world:
            raise ValueError(
                "streaming requires enough examples to give each rank at least one item per step"
            )
        self.count = count

    def __len__(self):
        return self.steps

    def iterate(self, skip, collate):
        rows = self.rows
        stream = iter(
            rows.sampler.stream(rows.read(), random.Random(self.seed), rows.options)
        )
        for step in range(self.steps):
            count = (
                step + 1
            ) * self.count // self.steps - step * self.count // self.steps
            batch = [
                row
                for i, row in enumerate(islice(stream, count))
                if i % self.world == self.rank
            ]
            if not batch:
                raise ValueError("sampler stream ended before the declared epoch size")
            if step >= skip:
                yield collate(batch)
