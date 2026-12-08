"""Build deterministic microbatches from the prepared index without loading question tokens."""

from collections import defaultdict
import random

from ..core.backbones import VARLEN_BACKENDS
from .prefix import reduces_dense_work


class UnbalancedBatches(ValueError):
    """A distributed epoch cannot retain all samples with these batch limits."""


def length_batches(indices, lengths, size, limit):
    batch: list[int] = []
    for i in sorted(indices, key=lengths.__getitem__):
        if batch and (len(batch) == size or lengths[i] * (len(batch) + 1) > limit):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def estimated_stream_width(chunk, metadata, lengths, stream_limit, dense):
    prefix = min(metadata[i].shared_prefix_length for i in chunk)
    if not prefix:
        return None
    width = sum(lengths[i] for i in chunk) - (len(chunk) - 1) * prefix
    if width > stream_limit:
        return None
    if dense:
        # Compare linear projections and quadratic attention against unpadded
        # questions, using the longest question to normalize the two costs.
        longest = lengths[chunk[-1]]
        separate = sum(lengths[i] * (longest + lengths[i]) for i in chunk)
        if width * (longest + width) > separate:
            return None
    return width


def shared_batches(metadata, lengths, config, rng):
    size = config["batch_size"]
    limit = config.get("max_batch_tokens", float("inf"))
    stream_limit = config["shared_prefix_max_tokens"]
    dense = config["attention_backend"] == "sdpa"
    materials = defaultdict(list)
    for i, row in enumerate(metadata):
        materials[row.material_id].append(i)
    groups = list(materials.values())
    rng.shuffle(groups)
    partial = []
    for start in range(0, len(groups), 128):
        remaining = [
            sorted(g, key=lengths.__getitem__) for g in groups[start : start + 128]
        ]
        # First try a full stream per material, then equally sized smaller
        # streams that can fill one microbatch without splitting a stream.
        fanout = size
        while fanout >= 2:
            streams = []
            leftovers = []
            for group in remaining:
                unused = []
                for j in range(0, len(group), fanout):
                    chunk = group[j : j + fanout]
                    width = None
                    if len(chunk) == fanout and lengths[chunk[-1]] * size <= limit:
                        width = estimated_stream_width(
                            chunk, metadata, lengths, stream_limit, dense
                        )
                    if width is not None:
                        streams.append((width, chunk))
                    else:
                        unused.extend(chunk)
                if unused:
                    leftovers.append(unused)
            streams.sort(key=lambda stream: stream[0])
            per_batch = size // fanout
            for j in range(0, len(streams), per_batch):
                partners = streams[j : j + per_batch]
                batch = [i for _, chunk in partners for i in chunk]
                width = partners[-1][0]
                longest = max(lengths[i] for i in batch)
                if len(batch) == size and (
                    not dense or reduces_dense_work(per_batch, width, size, longest)
                ):
                    yield batch
                else:
                    leftovers.extend(chunk for _, chunk in partners)
            remaining = leftovers
            if fanout % 2:
                break
            fanout //= 2
        singles = (i for group in remaining for i in group)
        for batch in length_batches(singles, lengths, size, limit):
            if len(batch) < size and limit == float("inf"):
                partial.extend(batch)
            else:
                yield batch
    yield from length_batches(partial, lengths, size, limit)


def training_batches(rows, config, seed, rank, world, *, backend=None, fallback=None):
    rng = random.Random(seed)
    lengths = [row.length for row in rows.metadata]
    units = getattr(rows, "joint_units", None)
    if units is not None:
        lengths = [lengths[unit[0]] for unit in units]
    if config.get("shared_prefix_training"):
        batches = list(shared_batches(rows.metadata, lengths, config, rng))
    else:
        order = list(range(len(lengths)))
        rng.shuffle(order)
        batches = []
        window = 512 if units is not None and config.get("optimize_for") else 128
        for start in range(0, len(order), window):
            batches.extend(
                length_batches(
                    order[start : start + window],
                    lengths,
                    config["batch_size"],
                    config.get("max_batch_tokens", float("inf")),
                )
            )
    if world > 1 and config.get("keep_all_examples"):
        needed = (-len(batches)) % world
        for batch in tuple(batches) if needed else ():
            while needed and len(batch) > 1:
                batches.append([batch.pop()])
                needed -= 1
            if not needed:
                break
        if needed:
            if fallback is not None:
                return training_batches(
                    rows, fallback, seed, rank, world, backend=backend
                )
            raise UnbalancedBatches(
                "cannot balance all training examples across ranks with this batch size"
            )
    if len(batches) < world:
        raise ValueError("one epoch must provide at least one batch per GPU")
    rng.shuffle(batches)
    if world > 1:
        batches = batches[: len(batches) // world * world]
        varlen = backend in VARLEN_BACKENDS
        paired = config.get("choice_consistency_weight") and units is None

        def work(batch):
            if config.get("trainable") == "head":
                return (
                    len(batch) if units is None else sum(len(units[i]) for i in batch)
                )
            main = attention_work([lengths[i] for i in batch], varlen)
            alternate = (
                [
                    rows.metadata[i].pair_length
                    for i in batch
                    if rows.metadata[i].pair_length
                ]
                if paired
                else []
            )
            return main + attention_work(alternate, varlen)

        batches.sort(key=work)
        groups = [batches[i : i + world] for i in range(0, len(batches), world)]
        rng.shuffle(groups)
        batches = [group[rank] for group in groups]
    if units is not None:
        return [[q for i in batch for q in units[i]] for batch in batches]
    return batches


def attention_work(lengths, varlen):
    # Dense attention sees the padded width; a variable-length backend sees the actual widths.
    # The linear term accounts for the projections and MLP on short inputs.
    if varlen:
        return sum(width * (1024 + width) for width in lengths)
    width = max(lengths, default=0)
    return len(lengths) * width * (1024 + width)
