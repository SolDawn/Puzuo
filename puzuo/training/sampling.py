"""Build deterministic microbatches from the prepared index without loading question tokens."""

from collections import defaultdict
import random

from ..core.backbones import VARLEN_BACKENDS
from .prefix import reduces_dense_work


class UnbalancedBatches(ValueError):
    """A distributed epoch cannot retain all samples with these batch limits."""


def length_batches(indices, lengths, size, limit, *, ordered=False):
    batch: list[int] = []
    longest = 0
    for i in indices if ordered else sorted(indices, key=lengths.__getitem__):
        if batch and (
            len(batch) == size or max(longest, lengths[i]) * (len(batch) + 1) > limit
        ):
            yield batch
            batch = []
            longest = 0
        batch.append(i)
        longest = max(longest, lengths[i])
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


def check_permutation(order, lengths):
    if sorted(order) != list(range(len(lengths))):
        raise ValueError("sampler.order must return each row index exactly once")


def sampled_batches(rows, units, lengths, config, rng):
    from ..core.catalog import plugin

    sampler, options = plugin("samplers", "random")
    ordered = getattr(sampler, "ordered_batches", False)
    if order_rows := getattr(sampler, "order_rows", None):
        metadata = (
            rows.metadata
            if units is None
            else [rows.metadata[unit[0]] for unit in units]
        )
        order = list(order_rows(metadata, rng, options))
    else:
        order = list(sampler.order(lengths, rng, options))
    check_permutation(order, lengths)
    batches = []
    window = config.get(
        "bucket_window",
        512 if units is not None and config.get("optimize_for") else 128,
    )
    for start in range(0, len(order), window):
        batches.extend(
            length_batches(
                order[start : start + window],
                lengths,
                config["batch_size"],
                config.get("max_batch_tokens", float("inf")),
                ordered=ordered,
            )
        )
    return ordered, batches


def balance_batches(batches, world):
    needed = (-len(batches)) % world
    # Split the largest microbatch evenly instead of creating singletons.
    while needed:
        index = max(range(len(batches)), key=lambda i: len(batches[i]))
        batch = batches[index]
        if len(batch) < 2:
            break
        cut = len(batch) // 2
        batches.insert(index + 1, batch[cut:])
        del batch[cut:]
        needed -= 1
    return needed


def assign_rank(batches, work, rank, world, rng):
    """Keep similar costs in the same step, and balance total work over the epoch."""
    ranked = sorted(((work(b), b) for b in batches), key=lambda item: item[0])
    groups = [ranked[i : i + world] for i in range(0, len(ranked), world)]
    rng.shuffle(groups)
    totals = [0] * world
    local = []
    for group in groups:
        workers = sorted(range(world), key=totals.__getitem__, reverse=True)
        for worker, (cost, batch) in zip(workers, group, strict=True):
            totals[worker] += cost
            if worker == rank:
                local.append(batch)
    return local


def training_batches(rows, config, seed, rank, world, *, backend=None, fallback=None):
    from .streaming import StreamBatches, StreamingRows

    if isinstance(rows, StreamingRows):
        return StreamBatches(rows, config, seed, rank, world)
    ordered = False
    rng = random.Random(seed)
    lengths = [row.length for row in rows.metadata]
    units = getattr(rows, "joint_units", None)
    if units is not None:
        lengths = [lengths[unit[0]] for unit in units]
    scheduling_lengths = lengths
    if (
        units is None
        and config.get("strategy") == "auto"
        and config.get("choice_consistency_weight")
    ):
        # The alternate view stays live alongside the main view during backward.
        scheduling_lengths = [row.length + row.pair_length for row in rows.metadata]
    if config.get("shared_prefix_training"):
        resolved = {**config, "attention_backend": backend} if backend else config
        batches = list(shared_batches(rows.metadata, scheduling_lengths, resolved, rng))
    else:
        ordered, batches = sampled_batches(rows, units, scheduling_lengths, config, rng)
    if world > 1 and config.get("keep_all_examples"):
        needed = balance_batches(batches, world)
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
    if ordered:
        batches = batches[: len(batches) // world * world][rank::world]
    else:
        rng.shuffle(batches)
    if not ordered and world > 1:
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

        batches = assign_rank(batches, work, rank, world, rng)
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
