class Random:
    """Seeded random ordering before length bucketing."""

    interface_version = 1

    def order(self, lengths, rng, options):
        ids = list(range(len(lengths)))
        rng.shuffle(ids)
        return ids


class Length:
    """Group similarly sized examples to reduce padding."""

    interface_version = 1

    def order(self, lengths, rng, options):
        return sorted(range(len(lengths)), key=lengths.__getitem__)


class Streaming:
    """Sequential training with a bounded randomization buffer and deterministic replay."""

    interface_version = 1
    parameters = {"buffer_size": {"type": "integer", "minimum": 1, "default": 512}}

    def stream(self, items, rng, options):
        from itertools import islice

        stream = iter(items)
        buffer = list(islice(stream, options["buffer_size"]))
        for item in stream:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = item
        rng.shuffle(buffer)
        yield from buffer

    def order(self, lengths, rng, options):
        return self.stream(range(len(lengths)), rng, options)


class Curriculum:
    """Present examples from easy to hard, using record difficulty or prompt length."""

    interface_version = 1
    ordered_batches = True

    def order(self, lengths, rng, options):
        return sorted(range(len(lengths)), key=lengths.__getitem__)

    def order_rows(self, metadata, rng, options):
        ids = list(range(len(metadata)))
        rng.shuffle(ids)
        return sorted(ids, key=lambda i: (metadata[i].difficulty, metadata[i].length))


class HardExamples(Curriculum):
    """Prioritize high-difficulty records while retaining one pass over the epoch."""

    interface_version = 1
    parameters = {
        "strength": {"type": "number", "minimum": 0, "maximum": 10, "default": 1.0}
    }

    def order_rows(self, metadata, rng, options):
        # Weighted random permutation without replacement.
        import math

        return sorted(
            range(len(metadata)),
            key=lambda i: (
                math.log(max(rng.expovariate(1), 1e-30))
                - options["strength"] * math.log1p(metadata[i].difficulty)
            ),
        )


class OnlineHard(Random):
    """Train on high-loss batches first next epoch, preserving the scheduled batch count."""

    interface_version = 1

    def order_feedback(self, batches, previous, options):
        def difficulty(i):
            unit = batches[i]
            return sum(previous.get(index, 0.0) for index in unit) / len(unit)

        return sorted(range(len(batches)), key=difficulty, reverse=True)


COMPONENTS = {
    "online-hard": OnlineHard,
    "random": Random,
    "length": Length,
    "streaming": Streaming,
    "curriculum": Curriculum,
    "hard-examples": HardExamples,
}
