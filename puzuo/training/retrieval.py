"""Capture matching tower vectors without a second encoder pass."""

from functools import cached_property

import torch
from torch.nn.functional import normalize

from ..recipe.network import tower_inputs


class Retrieval:
    def __init__(self, graph, terms):
        self.indices = {}
        for _, _, scope, _, options in terms:
            if scope != "retrieval":
                continue
            for key in ("query", "document"):
                name = options[key]
                stream, _ = tower_inputs(graph.plan, name)
                self.indices[name] = (
                    stream["id"] if "media" in stream else graph.inputs.index(stream)
                )

    def batch(self, batch):
        return TowerBatch(self.indices, batch) if self.indices else None


class TowerBatch:
    def __init__(self, indices, batch):
        self.indices = indices
        self.main = batch
        self.vectors = dict.fromkeys(indices)
        self.pairs = {}

    def get(self, options):
        key = (options["query"], options["document"])
        if key not in self.pairs:
            q, d = key
            self.pairs[key] = Pairs(
                self.vectors[q],
                self.vectors[d],
                self.main,
                self.indices[q],
                self.indices[d],
            )
        return self.pairs[key]


def identities(ids, lengths, stream):
    """Compare unpadded token IDs, with no dependency on padding or other streams."""
    texts = []
    for row, sizes in zip(ids, lengths, strict=True):
        start = sum(sizes[:stream])
        texts.append(tuple(row[start : start + sizes[stream]]))
    return texts


def unique_mask(values, device):
    first: dict[object, int] = {}
    return torch.tensor(
        [first.setdefault(x, i) == i for i, x in enumerate(values)], device=device
    )


class Pairs:
    def __init__(self, query, document, main, q_index, d_index):
        self.q = normalize(query.float(), dim=-1)
        self.d = normalize(document.float(), dim=-1)
        self.main = main
        self.indices = q_index, d_index
        self.matched = main[4][:, 1].to(query.device).bool()

    @cached_property
    def similarity(self):
        return (self.q * self.d).sum(-1)

    @cached_property
    def scores(self):
        return self.q @ self.d.T

    @cached_property
    def keys(self):
        ids = self.main[0].tolist()
        lengths = self.main.stream_lengths.tolist()
        import hashlib
        import json

        return tuple(
            [
                hashlib.sha256(json.dumps(row[i], sort_keys=True).encode()).digest()
                for row in self.main.media
            ]
            if isinstance(i, str)
            else identities(ids, lengths, i)
            for i in self.indices
        )

    @cached_property
    def queries(self):
        return unique_mask(self.keys[0], self.q.device)

    @cached_property
    def documents(self):
        return unique_mask(self.keys[1], self.q.device)

    @cached_property
    def positive(self):
        # A query may have several labeled positives. Include all their occurrences,
        # even when the same text appears on another row as a hard negative.
        queries, docs = self.keys
        group: dict[object, set[object]] = {}
        for q, d, accept in zip(
            queries, docs, self.main[4][:, 1].tolist(), strict=True
        ):
            if accept:
                group.setdefault(q, set()).add(d)
        return torch.tensor(
            [[d in group.get(q, ()) for d in docs] for q in queries],
            device=self.q.device,
        )
