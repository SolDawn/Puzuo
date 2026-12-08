"""Scoring invariants for variable option counts, normalization and ordinal supervision."""

from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from puzuo.core.heads import build_head
from puzuo.core.readouts import resolve_readout
from puzuo.core.scoring import decision_logits
from puzuo.training.losses import decision_nll, mask_inactive


class HeadTests(unittest.TestCase):
    def test_set_pooling_excludes_padding_and_reorders_with_candidates(self):
        head = build_head({"type": "candidate-set", "hidden_size": 8}, 4, 6, "cpu")
        features = torch.randn(2, 5, 4, requires_grad=True)
        counts = torch.tensor([2, 5])
        batch = (
            None,
            None,
            None,
            counts,
            torch.zeros(2, 5, dtype=torch.bool),
            None,
            None,
            None,
        )
        logits, _, _ = decision_logits(
            None,
            head,
            batch,
            "cpu",
            readout=resolve_readout("candidate-last"),
            features=features,
        )
        torch.testing.assert_close(
            logits[:1, :2], head.score_candidates(features[:1, :2])
        )
        order = [2, 4, 3, 0, 1]
        torch.testing.assert_close(
            head.score_candidates(features[1:, order]), logits[1:, order]
        )
        logits[0, :2].sum().backward()
        torch.testing.assert_close(
            features.grad[0, 2:], torch.zeros_like(features.grad[0, 2:])
        )

    def test_ordinal_probabilities_loss_and_gradients_for_mixed_level_counts(self):
        head = build_head({"type": "ordinal"}, 2, 4, "cpu")
        x = torch.randn(2, 2)
        counts = torch.tensor([2, 4])
        logits = head.score_questions(x, counts)
        thresholds = head.module.thresholds(x)
        p = thresholds.sigmoid()
        probs = mask_inactive(logits, counts).softmax(-1)
        torch.testing.assert_close(probs[0, :2], torch.stack((1 - p[0, 0], p[0, 0])))
        a, b, c = p[1]
        torch.testing.assert_close(
            probs[1], torch.stack((1 - a, a * (1 - b), a * b * (1 - c), a * b * c))
        )
        targets = F.one_hot(torch.tensor([1, 2]), 4).bool()
        loss = decision_nll(logits, counts, targets)
        log_pass = F.logsigmoid(thresholds)
        torch.testing.assert_close(
            loss,
            torch.stack(
                (
                    -log_pass[0, 0],
                    -log_pass[1, :2].sum() - F.logsigmoid(-thresholds[1, 2]),
                )
            ),
        )
        loss[0].backward()
        torch.testing.assert_close(
            head.module.thresholds.weight.grad[1:], torch.zeros(2, 2)
        )

    def test_cosine_is_invariant_to_positive_feature_and_weight_scaling(self):
        head = build_head({"type": "cosine"}, 3, 4, "cpu")
        x = torch.randn(2, 3)
        expected = head.score_questions(x).detach()
        with torch.no_grad():
            head.module.weight.mul_(3)
        torch.testing.assert_close(head.score_questions(x * 4), expected)
        self.assertTrue(torch.isfinite(head.score_questions(torch.zeros_like(x))).all())

    def test_count_aware_head_rejects_invalid_counts(self):
        head = build_head({"type": "candidate-set"}, 4, 3, "cpu")
        features = torch.randn(2, 3, 4)
        for values in (
            [0, 2],
            [1, 4],
            [-1, 2],
            [2],
            [[1], [2]],
            [1.5, 2.5],
            [True, True],
        ):
            with (
                self.subTest(values=values),
                self.assertRaisesRegex(ValueError, "option counts"),
            ):
                head.score_candidates(features, torch.tensor(values))
        torch.testing.assert_close(
            head.score_candidates(features),
            head.score_candidates(features, torch.tensor([3, 3])),
        )

    def test_ordinal_rejects_one_level_and_invalid_score_row_maps(self):
        from puzuo.recipe.compatibility import check_scoring_layout
        from puzuo.core.heads import resolve_head

        with self.assertRaisesRegex(ValueError, "at least two"):
            build_head({"type": "ordinal"}, 4, 1, "cpu")
        factory, _ = resolve_head({"type": "ordinal"})
        renderer = SimpleNamespace(
            tasks={"score": object()},
            candidate_scoring=False,
            view_labels={"score": ["low", "high"]},
            row_of={"high": 0, "low": 1},
        )
        self.assertEqual(
            [c.code for c in check_scoring_layout(renderer, factory)],
            ["head.row_layout"],
        )

    def test_cosine_scale_is_bounded_and_starts_at_ten(self):
        head = build_head({"type": "cosine"}, 2, 2, "cpu")
        features = torch.eye(2)
        with torch.no_grad():
            head.module.weight.copy_(features)
            torch.testing.assert_close(head.score_questions(features), 10 * features)
            for raw, expected in ((-1000, 1), (1000, 100)):
                head.module.scale_logit.fill_(raw)
                torch.testing.assert_close(
                    head.score_questions(features), expected * features
                )
