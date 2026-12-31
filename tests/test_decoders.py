"""Numerical references small enough to enumerate every possible tag path."""

from itertools import product
import unittest

import torch

from puzuo.core import catalog


class ChainTests(unittest.TestCase):
    def test_word_boundaries_and_order(self):
        from types import SimpleNamespace
        from puzuo.data.sequence import word_prompts, sequence_request
        from puzuo.core.tasks import CategoricalTask

        class Pieces:
            cls_token_id = 1
            sep_token_id = 2

            def __call__(self, words, **kwargs):
                return {"input_ids": [[ord(c) for c in word] for word in words]}

        template = SimpleNamespace(
            tokenizer=Pieces(),
            word_tags=["O", "X"],
            labels_for=lambda kind, n: ["A", "B"],
            row_of={"A": 0, "B": 1},
            tasks={"sequence": CategoricalTask()},
            spec={},
            max_tokens=7,
        )
        req = sequence_request(["New", "西", "Y"], {"X": "inside", "O": "outside"})
        req["questions"] = dict(reversed(req["questions"].items()))
        words = word_prompts(template, **req)
        self.assertEqual(list(words), ["0", "1", "2"])
        self.assertEqual([p.question_position for p in words.values()], [3, 4, 5])
        self.assertEqual(words["0"].keys, ["O", "X"])
        self.assertEqual(words["0"].input_ids, [1, 78, 101, 119, ord("西"), 89, 2])
        self.assertIs(words["0"].input_ids, words["2"].input_ids)
        template.max_tokens = 6
        with self.assertRaisesRegex(ValueError, "limit"):
            word_prompts(template, **req)

    def test_ragged_chain(self):
        code = catalog.python_code(
            "decoders", catalog.BUNDLED_COMPONENTS / "decoders/standard.py", name="crf"
        )
        model = catalog.instantiate(code).build(3, {})
        generator = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for param in model.parameters():
                param.normal_(generator=generator)
        lengths = (1, 4, 2)
        scores = torch.randn(sum(lengths), 3, generator=generator, requires_grad=True)
        labels = torch.randint(3, (len(scores),), generator=generator)
        targets = torch.nn.functional.one_hot(labels, 3)
        expected = []
        for x, y in zip(scores.split(lengths), labels.split(lengths), strict=True):
            paths = torch.tensor(list(product(range(3), repeat=len(x))))
            energy = (
                model.start[paths[:, 0]]
                + model.end[paths[:, -1]]
                + x[torch.arange(len(x)), paths].sum(1)
                + model.transitions[paths[:, :-1], paths[:, 1:]].sum(1)
            )
            expected.append(-energy.log_softmax(0)[(paths == y).all(1)].squeeze())
            self.assertEqual(model.best_path(x), paths[energy.argmax()].tolist())
        loss = model.nll(scores, targets, lengths).sum()
        reference = sum(expected)
        torch.testing.assert_close(loss, reference)
        params = [scores, *model.parameters()]
        actual = torch.autograd.grad(loss, params)
        wanted = torch.autograd.grad(reference, params)
        for a, b in zip(actual, wanted, strict=True):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(model(scores, lengths).exp(), wanted[0] + targets)
