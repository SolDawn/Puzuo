"""PCGrad should preserve private task heads across microbatch partitions."""

from types import SimpleNamespace
import unittest

import torch

from puzuo.core.structure import FeatureGraph
from puzuo.core.tasks import task_names
from puzuo.training.losses import decision_nll
from puzuo.training.session import TrainingSession


class PCGradTests(unittest.TestCase):
    def step(self, groups, pointwise=False):
        branches = {
            k: {"size": 2, "head": {"type": "linear"}} for k in ("noul", "choice")
        }
        graph = FeatureGraph({"branches": branches}, None, 1, 2, "cpu")
        x = torch.nn.Parameter(torch.tensor(1.0))
        with torch.no_grad():
            for head in graph.branches.values():
                head.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        session = TrainingSession(
            SimpleNamespace(head=graph),
            None,
            None,
            [x, *graph.parameters()],
            {"multi_task": "pcgrad"},
            SimpleNamespace(device=torch.device("cpu")),
        )
        dynamic = session.dynamic_gradients()
        for kinds in groups:
            views = ["noul"] * len(kinds) if pointwise else kinds
            counts = torch.full((len(kinds),), 2)
            logits = graph.route(x.expand(len(kinds), 1), counts, views, 2)
            truth = torch.tensor([[k == "noul", k == "choice"] for k in kinds])
            loss = decision_nll(logits, counts, truth)
            codes = [task_names().index(k) for k in kinds]
            batch = SimpleNamespace(
                main=SimpleNamespace(kinds=views),
                original_tasks=torch.tensor(codes),
                task_terms=dict(zip(codes, loss, strict=True)),
            )
            dynamic.backward(batch, 0.5)
        dynamic.finish()
        return (
            x.grad,
            graph.branches.noul.weight.grad,
            graph.branches.choice.weight.grad,
        )

    def test_independent_heads(self):
        combined = self.step([["noul", "choice"]])
        split = self.step([["noul"], ["choice"]])
        torch.testing.assert_close(combined, split)
        # Opposite gradients cancel on the shared scalar only.
        torch.testing.assert_close(combined[0], torch.tensor(0.0))
        for grad, target in zip(combined[1:], (0, 1), strict=True):
            ref = torch.tensor([1.0, -1.0]).softmax(0)
            ref[target] -= 1
            torch.testing.assert_close(grad.flatten(), ref / 2)

    def test_three_tasks_preserve_projection_order_across_microbatches(self):
        from itertools import permutations

        from puzuo.training.optimization import TaskGradients

        directions = torch.tensor([[1.0, 0.0], [-1.0, 1.0], [-1.0, -1.0]])
        for order in permutations(range(3)):
            for cuts in ((), (1,), (2,), (1, 2)):
                with self.subTest(order=order, cuts=cuts):
                    param = torch.nn.Parameter(torch.ones(2))
                    state = {}
                    dynamic = TaskGradients([param], "pcgrad", state)
                    for ids in torch.tensor(order).tensor_split(cuts):
                        batch = SimpleNamespace(
                            original_tasks=ids,
                            task_terms={
                                k: directions[k] @ param for k in ids.unique().tolist()
                            },
                        )
                        dynamic.backward(batch, 1.0)
                    dynamic.finish()
                    torch.testing.assert_close(param.grad, torch.tensor([-1.0, 0.0]))
                    self.assertEqual(state["conflicting_pairs"], 3)

    def test_pointwise_uses_actual_binary_route(self):
        for groups in ([["noul", "choice"]], [["noul"], ["choice"]]):
            x, binary, unused = self.step(groups, pointwise=True)
            torch.testing.assert_close(x, torch.tensor(0.0))
            torch.testing.assert_close(binary, torch.zeros_like(binary))
            self.assertIsNone(unused)

    def test_conditional_skip_and_shared_projector(self):
        linear = {"name": "linear", "options": {"output_size": 1}}
        config = {
            "branches": {
                k: {"size": 2, "head": {"type": "linear"}} for k in ("noul", "choice")
            },
            "projector": [linear] * 3,
            "connections": [
                {},
                {"from": -1, "add": 0, "when": ["noul"]},
                {"share": 1, "when": ["choice"]},
            ],
        }
        graph = FeatureGraph(config, None, 1, 2, "cpu")
        owners = graph.parameter_routes()
        self.assertEqual(owners[id(graph.projector[0].weight)], {"noul"})
        self.assertIs(graph.projector[1], graph.projector[2])
        self.assertEqual(owners[id(graph.projector[1].weight)], {"noul", "choice"})

    def test_zero_gradient_still_counts_as_shared(self):
        from puzuo.training.optimization import project

        params = [torch.nn.Parameter(torch.tensor(0.0)) for _ in range(2)]
        grads = {
            "a": {0: torch.tensor(1.0), 1: torch.tensor(0.0)},
            "b": {0: torch.tensor(-1.0), 1: torch.tensor(1.0)},
        }
        project(grads, params)
        self.assertEqual([p.grad.item() for p in params], [0.5, 1.5])
