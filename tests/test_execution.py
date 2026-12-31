"""Execution policy boundaries and numerical checks for optional fast paths."""

import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from puzuo.training.prefix import build_packed, visibility_mask
from puzuo.training.sampling import assign_rank, length_batches, balance_batches


class ExecutionTests(unittest.TestCase):
    def test_dense_fanout_preserves_positions_and_readout(self):
        prefix = [9] * 128
        rows = [dict(material_id=0, input_ids=prefix + [v] * 80) for v in range(4)]
        self.assertIsNone(
            build_packed(
                rows, 0, "causal", 4096, separate_shape=(4, 208), allow_split=False
            )
        )
        full = build_packed(
            rows,
            0,
            "causal",
            4096,
            separate_shape=(4, 208),
            dense_attention=False,
            allow_split=False,
        )
        self.assertEqual(full.ids.shape, (1, 448))
        packed = build_packed(rows, 0, "causal", 4096, separate_shape=(4, 208))
        self.assertEqual(packed.ids.shape, (2, 288))
        self.assertEqual(packed.tokens, 576)
        self.assertEqual(packed.read(packed.ids, "cpu").tolist(), list(range(4)))
        self.assertEqual(packed.read(packed.positions, "cpu").tolist(), [207] * 4)
        visible = packed.forward_args("cpu", "causal")["attention_mask"][:, 0]
        for row, stream, last in zip(
            rows, packed.read_sequence, packed.read_position, strict=True
        ):
            self.assertEqual(
                packed.ids[stream, visible[stream, last]].tolist(), row["input_ids"]
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_packed_cuda_mask(self):
        p = torch.arange(1031).repeat(2, 1)
        b = torch.where(p < 512, -1, (p - 512) // 157)
        p = torch.where(b < 0, p, 512 + (p - 512) % 157)
        b[1, -31:] = -2
        for mode in ("causal", "prefix", "blocks"):
            cpu = visibility_mask(p, b, mode)
            out = visibility_mask(p.cuda(), b.cuda(), mode)
            self.assertTrue(torch.equal(cpu, out.cpu()))

    def test_input_reuse_requires_same_data_and_eval_mode(self):
        from puzuo.core.network import repeated_streams

        entries = [dict(source="state", encoder="main")] * 2
        ids = torch.tensor([[1, 2, 1, 2], [3, 3, 0, 0]])
        sizes = torch.tensor([[2, 2], [1, 1]])
        starts = sizes.cumsum(1) - sizes
        module = torch.nn.Dropout()
        self.assertFalse(repeated_streams(entries, module, ids, sizes, starts))
        self.assertEqual(
            repeated_streams(entries, module.eval(), ids, sizes, starts), {1: 0}
        )
        ids[0, 3] = 7
        self.assertFalse(repeated_streams(entries, module, ids, sizes, starts))

    def test_batch_cost_and_rank_balance(self):
        self.assertEqual(
            list(length_batches([0, 1, 2], [100, 2, 1], 4, 120, ordered=True)),
            [[0], [1, 2]],
        )
        batches = [[0, 1], [2, 3, 4, 5]]
        self.assertEqual(balance_batches(batches, 3), 0)
        self.assertEqual(batches, [[0, 1], [2, 3], [4, 5]])
        costs = [1, 2, 3, 4, 5, 6, 7, 8]
        left, right = [
            assign_rank(costs, int, r, 2, random.Random(42)) for r in range(2)
        ]
        self.assertEqual(sum(left), sum(right))
        self.assertEqual(sorted(left + right), costs)
        self.assertTrue(all(abs(a - b) == 1 for a, b in zip(left, right, strict=True)))

    def test_activation_estimate_includes_shared_repetitions(self):
        from puzuo.analysis import graph_activation_bytes

        net = dict(
            inputs=[dict(id="a"), dict(id="b")],
            nodes=[
                {"id": "q", "from": ["a"], "block": {"name": "project"}},
                {"id": "d", "from": ["b"], "share": "q"},
                {"id": "out", "from": ["q", "d"], "block": {"name": "stack"}},
            ],
        )
        stages = {
            f"network.{name}": dict(output=4, repeat=n)
            for name, n in [("q", 2), ("d", 2), ("out", 1)]
        }
        self.assertEqual(
            graph_activation_bytes(net, [3, 5], stages, 7),
            7 * 4 * 4 * (3 * 2 + 5 * 2 + 8),
        )

    def test_auto_scheduling_accounts_for_paired_views(self):
        from puzuo.training.sampling import training_batches

        rows = SimpleNamespace(
            metadata=[SimpleNamespace(length=32, pair_length=32)] * 8
        )
        config = dict(
            batch_size=4,
            max_batch_tokens=128,
            strategy="auto",
            choice_consistency_weight=1,
        )
        batches = training_batches(rows, config, 17, 0, 1)
        self.assertEqual(list(map(len, batches)), [2] * 4)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(8)))

    def test_cache_reopens_after_worker_transfer(self):
        import pickle
        import sqlite3
        from contextlib import closing
        from puzuo.training.features import FeatureRows

        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "cache.sqlite3"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE features(idx,paired,metadata,value)")
                db.execute(
                    "INSERT INTO features VALUES(0,0,'{}',?)",
                    (torch.ones(3).numpy().tobytes(),),
                )
                db.commit()
            entries = SimpleNamespace(
                metadata=[SimpleNamespace(pair_length=0)], joint_units=None
            )
            cache = FeatureRows(entries, path, 3, False)
            with patch(
                "puzuo.training.features.sqlite3.connect", wraps=sqlite3.connect
            ) as connect:
                cache[0]["feature"].zero_()
                torch.testing.assert_close(cache[0]["feature"], torch.ones(3))
                self.assertEqual(connect.call_count, 1)
                clone = pickle.loads(pickle.dumps(cache))
                torch.testing.assert_close(clone[0]["feature"], torch.ones(3))
                self.assertEqual(connect.call_count, 2)
            del cache, clone

    def test_oom_retry_budget_and_incomplete_checkpoint(self):
        from puzuo.training.planning import recover_oom
        from puzuo.runs.checkpoints import seal

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                resume=None, settings=["training.batch_size=8"], retry_root=root
            )
            config = dict(batch_size=8, gradient_accumulation=1, oom_retries=2)
            self.assertTrue(recover_oom(args, config, 1))
            self.assertEqual(
                [s for s in args.settings if "batch_size" in s],
                ["training.batch_size=4"],
            )
            self.assertFalse(any("oom_retries" in s for s in args.settings))
            for step in (1, 2, 3):
                path = root / "checkpoints" / f"step-{step}"
                path.mkdir(parents=True)
                (path / "weights").write_bytes(b"data")
                state = path / "training_state.pt"
                if step != 3:
                    state.write_bytes(b"state")
                seal(path)
                if step != 1:
                    state.write_bytes(b"invalid")
            self.assertTrue(recover_oom(args, dict(config, batch_size=4), 2))
            self.assertEqual(args.resume.name, "step-1")
            self.assertEqual(args.micro_limit, 2)
            self.assertFalse(recover_oom(args, config, 3))

    def test_delivery_rehashes_changed_weights(self):
        from puzuo.artifacts.deployment import staged_hashes, staged_sha256, file_sha256

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("puzuo.artifacts.deployment.file_sha256", wraps=file_sha256) as sha,
        ):
            w = Path(tmp) / "model.safetensors"
            w.write_bytes(b"abc")
            with staged_hashes():
                first = staged_sha256(w)
                self.assertEqual(first, staged_sha256(w))
                self.assertEqual(sha.call_count, 1)
                w.write_bytes(b"changed")
                self.assertNotEqual(staged_sha256(w), first)
            staged_sha256(w)
            self.assertEqual(sha.call_count, 3)
