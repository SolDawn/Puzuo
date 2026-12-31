"""Local-batch retrieval contracts and token block invariants."""

import math
from pathlib import Path
import unittest

import torch
import yaml

from puzuo.core.catalog import BUNDLED_COMPONENTS, default_plugin
from puzuo.core.contracts import DiagnosticError
from puzuo.core.discovery import available_components
from puzuo.core.network import TokenGraph
from puzuo.core.readouts import resolve_readout
from puzuo.dashboard.assembly import assembly_matches
from puzuo.recipe.network import declared_network
from puzuo.training.batching import DecisionBatch
from puzuo.training.retrieval import Pairs


def pairs(rows, q, d):
    labels = torch.tensor([ok for _, _, ok in rows], dtype=torch.bool)
    ids = torch.tensor([[a, b, 0] for a, b, _ in rows])
    main = DecisionBatch((ids, None, None, None, torch.stack((~labels, labels), 1)))
    main.stream_lengths = torch.ones((len(rows), 2), dtype=torch.long)
    return Pairs(q, d, main, 0, 1)


def loss(name, batch, **options):
    return default_plugin("losses", name).compute(
        None, None, None, None, options, pairs=batch
    )


class RetrievalTests(unittest.TestCase):
    def test_multiple_positives_and_duplicate_documents(self):
        rows = [(1, 2, True), (1, 3, True), (2, 2, False), (1, 4, False)]
        q = torch.ones(4, 2, requires_grad=True)
        d = torch.ones(4, 2, requires_grad=True)
        batch = pairs(rows, q, d)
        self.assertEqual(batch.positive[0].tolist(), [True, True, True, False])
        self.assertEqual(batch.documents.tolist(), [True, True, False, True])
        values = loss("info-nce", batch, temperature=1, symmetric=False)
        torch.testing.assert_close(
            values, torch.tensor([math.log(1.5)] * 2 + [0.0, 0.0])
        )
        reverse = loss("info-nce", batch, temperature=1, symmetric=True)
        torch.testing.assert_close(
            reverse, torch.tensor([math.log(3) / 2] * 2 + [0.0, 0.0])
        )
        reverse.sum().backward()
        for x in (q, d):
            self.assertTrue(x.grad.isfinite().all())

    def test_mine_only_the_hardest_negative_and_backpropagate(self):
        q = torch.tensor([[1.0, 0.0]] * 3, requires_grad=True)
        d = torch.tensor([[0.0, 1.0], [0.6, 0.8], [-1.0, 0.0]], requires_grad=True)
        batch = pairs([(1, 1, True), (1, 2, False), (1, 3, False)], q, d)
        hard = loss("hard-negative", batch, top_k=1, margin=0.2)
        torch.testing.assert_close(hard, torch.tensor([0.8, 0.0, 0.0]))
        pair = loss("pair-contrastive", batch, margin=0.2)
        torch.testing.assert_close(pair, torch.tensor([1.0, 0.16, 0.0]))
        (pair + hard).sum().backward()
        for x in (q, d):
            self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_empty_candidate_sets_are_finite(self):
        for accept in (False, True):
            q = torch.randn(1, 3, requires_grad=True)
            batch = pairs([(1, 2, accept)], q, torch.randn_like(q))
            values = loss("hard-negative", batch, top_k=8, margin=0.1) + loss(
                "info-nce", batch, temperature=0.07, symmetric=True
            )
            self.assertEqual(values.item(), 0)
            values.sum().backward()
            self.assertTrue(q.grad.isfinite().all())


class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = list(available_components(BUNDLED_COMPONENTS))

    def block(self, block, width=8):
        network = {
            "inputs": [{"id": "x", "source": "state"}],
            "nodes": [{"id": "y", "block": block, "from": "x"}],
            "output": "y",
        }
        return TokenGraph(
            declared_network({"network": network}, self.catalog), width, []
        )

    def test_shapes_and_rotation(self):
        for block, width, reason in [
            ("rope", 7, "even"),
            ("gqa-block", 12, "even"),
            ({"name": "gqa", "kv_heads": 3}, 8, "kv_heads"),
        ]:
            with self.assertRaisesRegex(DiagnosticError, reason):
                self.block(block, width)
        x = torch.randn(2, 6, 8)
        y, _ = self.block("rope").stacks[0][0](
            (x,), (torch.ones(2, 6, dtype=torch.bool),)
        )
        torch.testing.assert_close(y[:, 0], x[:, 0])
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        self.assertFalse(torch.equal(y[:, 1], x[:, 1]))

    def test_causal_prefix_and_padding(self):
        x = torch.randn(2, 6, 8)
        valid = torch.arange(6)[None, :] < torch.tensor([[3], [6]])
        for block in ("conv1d", "gqa", "gqa-block"):
            for causal in (True, False):
                graph = self.block({"name": block, "causal": causal})
                op = graph.stacks[0][0]
                y, _ = op((x,), (valid,))
                short, _ = op((x[:, :3],), (valid[:, :3],))
                rows = 2 if causal else 1
                torch.testing.assert_close(y[:rows, :3], short[:rows])
                output = graph({"x": (x, valid)}, resolve_readout("question-mean"))
                output.sum().backward()
                self.assertTrue(
                    all(p.grad.isfinite().all() for p in graph.parameters())
                )

    def test_gated_fusion_interpolates(self):
        op = default_plugin("blocks", "gated-fusion").build((8, 8), {"bias": 0})
        torch.nn.init.zeros_(op.gate.weight)
        x, y = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
        valid = torch.ones(2, 3, dtype=torch.bool)
        combined, mask = op((x, y), (valid, valid))
        torch.testing.assert_close(combined, (x + y) / 2)
        self.assertIs(mask, valid)

    def test_workbench_tower_checks(self):
        raw = yaml.safe_load(
            (
                Path(__file__).resolve().parents[1] / "recipes/dual-tower/model.yaml"
            ).read_text()
        )
        selected = {"types": ["matching"], "losses": ["nll", "info-nce"]}
        raw["loss"] = ["nll", {"name": "info-nce"}]

        def preview():
            return assembly_matches(self.catalog, selected, raw, width=8)

        result = preview()
        self.assertTrue(result["ok"], result["conflicts"])
        for key, reason in [
            ("similarity", "independent"),
            ("missing", "unknown"),
            ("d", "distinct"),
        ]:
            raw["loss"][1]["query"] = key
            self.assertIn(reason, str(preview()["conflicts"]))
        raw["loss"][1].pop("query")
        raw["training"]["batch_size"] = 1
        self.assertIn("training.batch_size", str(preview()["conflicts"]))
        del raw["network"]
        self.assertIn("info-nce", preview()["unavailable"]["losses"])
