"""Dataflow, isolation, weight sharing and visible errors for token graphs."""

import unittest
import torch

from puzuo.core.catalog import BUNDLED_COMPONENTS
from puzuo.core.contracts import DiagnosticError
from puzuo.core.discovery import available_components
from puzuo.core.network import TokenGraph
from puzuo.core.readouts import resolve_readout
from puzuo.recipe.network import declared_network


class TokenGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = list(available_components(BUNDLED_COMPONENTS))

    def graph(self, nodes, sources=("state",), output="result"):
        raw = {
            "network": {
                "inputs": [
                    {"id": f"in{i}", "source": v} for i, v in enumerate(sources)
                ],
                "nodes": nodes,
                "output": output,
            }
        }
        return TokenGraph(declared_network(raw, self.catalog), 8, [])

    def test_disallows_cycles_unknown_inputs_unused_nodes_and_misaligned_joins(self):
        result = {"id": "result", "block": "pool", "from": "in0"}
        for nodes, reason in [
            ([dict(result, **{"from": "result"})], "cycle"),
            ([dict(result, **{"from": "missing"})], "unknown"),
            ([result, dict(result, id="unused")], "disconnected"),
            ([result, result], "distinct"),
            ([dict(result, repeat=0)], "repeat"),
            ([dict(result, block="cross-attention")], "expects 2"),
            ([dict(result, block={"name": "transformer", "heads": 3})], "divisible"),
            (
                [
                    dict(
                        result,
                        block={"name": "project", "width": 4},
                        tie=True,
                        repeat=2,
                    )
                ],
                "tied repetitions",
            ),
            ([dict(result, block={"name": "moe", "top_k": 5})], "top_k"),
        ]:
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(DiagnosticError, reason),
            ):
                self.graph(nodes)
        with self.assertRaisesRegex(DiagnosticError, "aligned sequences"):
            self.graph(
                [{"id": "result", "block": "concat", "from": ["in0", "in1"]}],
                ("state", "question"),
            )

    def test_forward_references_parallel_branches_and_masks(self):
        graph = self.graph(
            [
                {"id": "result", "block": "cross-attention", "from": ["sum", "memory"]},
                {"id": "sum", "block": "add", "from": ["first", "in0"]},
                {"id": "memory", "block": "stack", "from": ["in1", "in2"]},
                {
                    "id": "first",
                    "block": {"name": "project", "width": 8},
                    "from": "in0",
                },
            ],
            ("state.a", "state.b", "state.c"),
        )
        streams = {
            f"in{i}": (
                torch.randn(2, 4 + i, 8, requires_grad=True),
                torch.arange(4 + i) < torch.tensor([[2], [4 + i]]),
            )
            for i in range(3)
        }
        read = resolve_readout("question-mean")
        out = graph(streams, read)
        self.assertEqual(out.shape, (2, 8))
        altered = {
            k: (x.masked_fill(~mask[..., None], 123), mask)
            for k, (x, mask) in streams.items()
        }
        torch.testing.assert_close(out, graph(altered, read))
        out.square().sum().backward()
        for x, mask in streams.values():
            self.assertGreater(x.grad[mask].abs().sum().item(), 0)
            self.assertEqual(x.grad[~mask].abs().sum().item(), 0)

    def test_repeat_tie_selective_scan_and_sparse_expert_gradients(self):
        for name in ("transformer", "mamba", "moe"):
            with self.subTest(name=name):
                node = {"id": "result", "block": name, "from": "in0", "repeat": 2}
                independent = self.graph([node])
                tied = self.graph([dict(node, tie=True)])

                def count(graph):
                    return sum(p.numel() for p in graph.parameters())

                self.assertEqual(count(independent), 2 * count(tied))
                tokens = torch.randn(2, 5, 8, requires_grad=True)
                mask = torch.arange(5) < torch.tensor([[3], [5]])
                read = resolve_readout("question-mean")
                output = tied({"in0": (tokens, mask)}, read)
                alone = tied({"in0": (tokens[:1, :3], mask[:1, :3])}, read)
                torch.testing.assert_close(output[:1], alone)
                output.square().mean().backward()
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in tied.parameters()
                    )
                )
                if name == "moe":
                    self.assertGreater(
                        tied.stacks[0][0].router.weight.grad.abs().sum().item(), 0
                    )

    def test_shared_encoder_buckets_keep_samples_and_padding_independent(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from puzuo.core.attention import BackboneBatch

        graph = self.graph(
            [
                {"id": "a", "from": "in0", "block": "pool"},
                {"id": "b", "from": "in1", "block": "pool"},
                {"id": "result", "from": ["a", "b"], "block": "concat"},
            ],
            ("state.a", "state.b"),
        )
        model = SimpleNamespace(config=SimpleNamespace(model_type="mock"))
        adapter = Mock()
        adapter.forward_hidden.side_effect = lambda model, batch: (
            batch.ids.float().unsqueeze(-1).expand(-1, -1, 8)
        )
        for sizes, expected_calls in [([[4, 5], [2, 1]], 1), ([[4, 6], [2, 1]], 2)]:
            lens = torch.tensor(sizes)
            ids = torch.arange(1, 21).view(2, 10)
            batch = BackboneBatch(
                ids,
                ids > 0,
                lens.sum(1),
                torch.zeros(2, dtype=torch.long),
                torch.device("cpu"),
                "causal",
            )
            with patch("puzuo.core.network.backbone_adapter", return_value=adapter):
                result = graph.encode(
                    model, batch, lens, resolve_readout("question-mean"), False
                )
            self.assertEqual(adapter.forward_hidden.call_count, expected_calls)
            adapter.reset_mock()
            self.assertEqual(result[0, 0], 2.5)
            self.assertEqual(result[0, -1], 7 if expected_calls == 1 else 7.5)
            self.assertEqual(result[1, 0], 11.5)
            self.assertEqual(result[1, -1], 13)
            graph.max_streams_per_call = 1
            with patch("puzuo.core.network.backbone_adapter", return_value=adapter):
                separate = graph.encode(
                    model, batch, lens, resolve_readout("question-mean"), False
                )
            self.assertEqual(adapter.forward_hidden.call_count, 2)
            torch.testing.assert_close(separate, result)
            adapter.reset_mock()
            graph.max_streams_per_call = 4

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_scan_values_masks_and_gradients(self):
        from importlib.util import find_spec

        if not find_spec("triton"):
            self.skipTest("requires Triton")
        from puzuo.core.scan import scan
        from puzuo.core.catalog import implementation

        reference = implementation("blocks", "mamba").build.__globals__[
            "reference_scan"
        ]
        torch.manual_seed(73)
        for n in (4, 8, 16, 32):
            x = torch.randn(3, 37, 32, device="cuda")
            mask = torch.arange(37, device="cuda") < torch.tensor(
                [[21], [37], [1]], device="cuda"
            )
            args = [
                v.requires_grad_()
                for v in (
                    x,
                    torch.rand_like(x) * 0.2,
                    -torch.rand(32, n, device="cuda"),
                    torch.randn(3, 37, n, device="cuda"),
                    torch.randn(3, 37, n, device="cuda"),
                )
            ]
            ref = reference(*args, mask)
            fused = scan(*args, mask)
            grad = torch.randn_like(ref)
            for a, b in zip(
                [ref, *torch.autograd.grad(ref, args, grad)],
                [fused, *torch.autograd.grad(fused, args, grad)],
                strict=True,
            ):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=8e-5)
            with torch.inference_mode():
                torch.testing.assert_close(scan(*args, mask), ref, rtol=1e-4, atol=1e-5)
