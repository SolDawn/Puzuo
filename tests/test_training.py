"""CPU regressions for the training stack."""

import copy
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from transformers import (
    BertConfig,
    BertModel,
    LlamaConfig,
    LlamaModel,
    Qwen2Config,
    Qwen2Model,
    Qwen3Config,
    Qwen3Model,
)

from puzuo.core.attention import BackboneBatch, attention_mask
from puzuo.core.backbones import FLASH_BLOCKS_BACKEND, validate_attention_backend
from puzuo.core.flash_blocks import (
    flash_blocks_inputs,
    register_flash_blocks,
    unpack_flash_blocks,
)
from puzuo.core.readouts import resolve_readout
from puzuo.core.scoring import decision_logits, read_hidden
from puzuo.core.tasks import CategoricalTask
from puzuo.data.prepared import RowInfo
from puzuo.evaluate import fit_temperatures
from puzuo.training.batching import collate, collate_training
from puzuo.training.losses import choice_consistency_loss, decision_nll, ordinal_loss
from puzuo.training.prefix import pack_inputs
from puzuo.training.sampling import training_batches


class TrainingTests(unittest.TestCase):
    def test_automatic_batching_packs_short_inputs_and_preserves_explicit_limits(self):
        from unittest.mock import patch
        from puzuo.training.performance import automatic_batching

        config = {
            "batch_size": 1,
            "gradient_accumulation": 8,
            "seed": 42,
            "optimize_for": "speed",
            "trainable": "all",
            "automatic_options": ["batch_size", "gradient_accumulation"],
            "max_batch_tokens": 280,
        }

        class Rows:
            metadata = [
                RowInfo(length, "choice", None, None, 0)
                for length in [32] * 16 + [224] * 8
            ]

            def __len__(self):
                return len(self.metadata)

        rows = Rows()
        model = SimpleNamespace(
            hidden_size=128, intermediate_size=256, num_hidden_layers=2
        )
        distributed = SimpleNamespace(world=1, device=torch.device("cuda:0"))
        with patch("torch.cuda.mem_get_info", return_value=(2**30, 2**30)):
            settings = automatic_batching(
                rows, config, model, [], distributed, "sdpa", True
            )
            self.assertEqual(settings["max_batch_tokens"], 280)
            self.assertLess(settings["gradient_accumulation"], 8)
            groups = training_batches(rows, {**config, **settings}, 42, 0, 1)
            self.assertEqual(
                sorted(i for group in groups for i in group), list(range(24))
            )
            self.assertEqual(sorted(map(len, groups)), [1] * 8 + [8, 8])
            self.assertEqual(
                automatic_batching(
                    rows,
                    {**config, "automatic_options": []},
                    model,
                    [],
                    distributed,
                    "sdpa",
                    True,
                ),
                {},
            )

    def test_automatic_batching_does_not_discard_an_unpaired_gpu_batch(self):
        from unittest.mock import patch
        from puzuo.training.performance import automatic_batching

        class Rows:
            def __init__(self, count):
                self.metadata = [RowInfo(40, "choice", None, None, 0)] * count

            def __len__(self):
                return len(self.metadata)

        config = {
            "batch_size": 1,
            "gradient_accumulation": 8,
            "seed": 42,
            "optimize_for": "speed",
            "trainable": "all",
            "automatic_options": ["batch_size", "gradient_accumulation"],
        }
        model = SimpleNamespace(
            hidden_size=128, intermediate_size=256, num_hidden_layers=2
        )
        distributed = SimpleNamespace(world=2, device=torch.device("cuda:0"))
        tensor = torch.tensor
        with (
            patch("torch.cuda.mem_get_info", return_value=(2**30, 2**30)),
            patch("puzuo.training.performance.dist.all_reduce"),
            patch(
                "puzuo.training.performance.torch.tensor",
                side_effect=lambda value, **kw: tensor(value),
            ),
        ):
            rows = Rows(72)
            settings = automatic_batching(
                rows, config, model, [], distributed, "sdpa", True
            )
            self.assertEqual(settings["batch_size"], 8)
            plan = {**config, **settings}
            batches = [
                training_batches(rows, plan, 42, rank, 2, fallback=config)
                for rank in range(2)
            ]
            self.assertEqual(len(batches[0]), len(batches[1]))
            self.assertEqual(
                sorted(i for rank in batches for batch in rank for i in batch),
                list(range(72)),
            )
            # With room for only one row per batch an odd number of rows cannot
            # be evenly divided. Keep the recipe's original policy in that case.
            rows = Rows(9)
            self.assertEqual(
                automatic_batching(
                    rows,
                    {**config, "max_batch_tokens": 40},
                    model,
                    [],
                    distributed,
                    "sdpa",
                    True,
                ),
                {},
            )
            limited = {**plan, "max_batch_tokens": 40}
            for rank in range(2):
                self.assertEqual(
                    training_batches(rows, limited, 42, rank, 2, fallback=config),
                    training_batches(rows, config, 42, rank, 2),
                )

    def test_task_weights_scale_original_question_views_and_report_raw_loss(self):
        from puzuo.core.heads import build_head
        from puzuo.core.tasks import resolve_tasks
        from puzuo.training.session import TrainingDecider

        tasks = resolve_tasks(["noul", "score"])
        head = build_head({"type": "linear"}, 2, 3, "cpu")
        with torch.no_grad():
            head.module.weight.zero_()
        rows = [
            {
                "type": "noul",
                "original_type": "choice",
                "feature": torch.tensor([1.0, 0.0]),
                "input_length": 3,
                "num_options": 2,
                "target": 0,
            },
            {
                "type": "score",
                "feature": torch.tensor([0.0, 1.0]),
                "input_length": 3,
                "num_options": 3,
                "target": 2,
            },
        ]
        batch = collate_training(
            rows, 0, {"noul": [0, 1], "score": [0, 1, 2]}, tasks=tasks
        )
        model = TrainingDecider(
            None,
            head,
            torch.device("cpu"),
            "causal",
            readout=resolve_readout("question-mean"),
            tasks=tasks,
            task_weights={"choice": 2, "score": 3},
        )
        loss, _, by_task = model(batch)
        expected = torch.tensor([2.0, 3.0]).log()
        from puzuo.core.tasks import task_names

        totals = torch.zeros(len(task_names()))
        totals[task_names().index("choice")] = expected[0]
        totals[task_names().index("score")] = expected[1]
        torch.testing.assert_close(by_task, totals)
        torch.testing.assert_close(loss, (expected * torch.tensor([2.0, 3.0])).sum())
        loss.backward()
        torch.testing.assert_close(
            head.module.weight.grad,
            torch.tensor([[-1.0, 1.0], [1.0, 1.0], [0.0, -2.0]]),
        )

    def test_pissa_reports_each_missing_target_even_when_another_matches(self):
        from puzuo.artifacts.pissa import projections

        model = torch.nn.Sequential(
            torch.nn.ModuleDict({"proj": torch.nn.Linear(3, 2)})
        )
        self.assertEqual(len(projections(model, ["proj", "0.proj"], 1)), 1)
        with self.assertRaisesRegex(
            ValueError, "unmatched PiSSA target modules: other, roj$"
        ):
            projections(model, ["0.proj", "roj", "other"], 1)

    def test_exact_pissa_factors_match_public_peft_initialization(self):
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from puzuo.artifacts.pissa import apply_initial, projections, save_initial

        base = torch.nn.Sequential(torch.nn.Linear(12, 8), torch.nn.Linear(8, 5))
        config = LoraConfig(
            r=3, lora_alpha=8, target_modules=["0", "1"], use_rslora=True
        )
        official = copy.deepcopy(config)
        official.init_lora_weights = "pissa"
        expected = get_peft_model_state_dict(
            get_peft_model(copy.deepcopy(base), official), save_embedding_layers=False
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "initial.safetensors"
            layers = projections(base, config.target_modules, config.r)
            save_initial(layers, path, config, "pissa")
            actual = apply_initial(layers, path, config, initialize_adapter=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_pissa_initialization_preserves_the_projection_and_replays_across_devices(
        self,
    ):
        from peft import (
            LoraConfig,
            get_peft_model,
            get_peft_model_state_dict,
            set_peft_model_state_dict,
        )
        from puzuo.artifacts.pissa import apply_initial, projections, save_initial

        config = Qwen3Config(
            vocab_size=20,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        backbone = Qwen3Model(config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        adapter = LoraConfig(r=4, target_modules=["q_proj"], lora_alpha=8)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), TemporaryDirectory() as directory:
                restored = copy.deepcopy(backbone).to(dtype)
                initial = (
                    restored.layers[0].self_attn.q_proj.weight.detach().float().clone()
                )
                source = copy.deepcopy(restored).to(device)
                path = Path(directory) / "initial.safetensors"
                layers = projections(source, adapter.target_modules, adapter.r)
                save_initial(layers, path, adapter, "pissa_niter_4")
                torch.testing.assert_close(
                    source.layers[0].self_attn.q_proj.weight.cpu().float(),
                    initial,
                    rtol=0,
                    atol=0,
                )
                apply_initial(layers, path, adapter)
                cpu_layers = projections(restored, adapter.target_modules, adapter.r)
                state = apply_initial(
                    cpu_layers, path, adapter, initialize_adapter=True
                )
                residual = restored.layers[0].self_attn.q_proj.weight.detach().float()
                torch.testing.assert_close(
                    source.layers[0].self_attn.q_proj.weight.cpu().float(),
                    residual,
                    rtol=0,
                    atol=0,
                )
                wrapped = get_peft_model(restored, adapter)
                set_peft_model_state_dict(wrapped, state)
                actual = get_peft_model_state_dict(wrapped, save_embedding_layers=False)
                torch.testing.assert_close(actual, state, rtol=0, atol=0)
                (a,) = [v for k, v in actual.items() if k.endswith(".lora_A.weight")]
                (b,) = [v for k, v in actual.items() if k.endswith(".lora_B.weight")]
                delta = (adapter.lora_alpha / adapter.r * b) @ a
                self.assertGreater(delta.norm().item(), 0)
                tolerance = torch.finfo(dtype).eps * initial.abs().max().item()
                torch.testing.assert_close(
                    residual + delta, initial, atol=tolerance, rtol=0
                )

    def test_flash_blocks_rejects_cpu_in_training_preflight(self):
        with self.assertRaisesRegex(
            ValueError, "Qwen2 FlashAttention blocks requires a CUDA device"
        ):
            validate_attention_backend(
                {"model_type": "qwen2"}, "blocks", "flash_attention_2", "cpu"
            )

    def test_flash_blocks_layout_shares_material_and_isolates_questions(self):
        device = torch.device("cpu")
        rows = [
            {"input_ids": [7, 8, 1], "prefix_length": 2, "material_id": 1},
            {"input_ids": [20, 21], "prefix_length": 1, "material_id": 2},
            {"input_ids": [7, 8, 2, 3], "prefix_length": 2, "material_id": 1},
        ]
        packed = pack_inputs(rows, 0, "blocks", 16)
        args, flat, shape = flash_blocks_inputs(None, None, None, device, packed)
        layout = args["puzuo_blocks"]
        self.assertEqual(args["input_ids"].tolist(), [[7, 8, 1, 2, 3, 20, 21]])
        self.assertEqual(args["position_ids"].tolist(), [[0, 1, 2, 2, 3, 0, 1]])
        self.assertEqual(layout.cu_queries.tolist(), [0, 2, 3, 5, 6, 7])
        self.assertEqual(layout.cu_keys.tolist(), [0, 2, 5, 9, 10, 12])
        self.assertEqual(
            layout.gather_kv.tolist(), [0, 1, 0, 1, 2, 0, 1, 3, 4, 5, 5, 6]
        )
        self.assertEqual((layout.max_queries, layout.max_keys), (2, 4))
        self.assertEqual(
            unpack_flash_blocks(args["input_ids"].unsqueeze(-1), flat, shape)
            .squeeze(-1)
            .tolist(),
            [[7, 8, 1, 2, 3], [20, 21, 0, 0, 0]],
        )

        class Decoder:
            config = SimpleNamespace(
                model_type="qwen2", _attn_implementation=FLASH_BLOCKS_BACKEND
            )

            def __call__(
                self, input_ids, position_ids, attention_mask, puzuo_blocks, use_cache
            ):
                return SimpleNamespace(
                    last_hidden_state=input_ids.unsqueeze(-1).float()
                )

        class InputReadout:
            supports_packed = True

            def pool_from_inputs(self, hidden, mask, lengths, layout, inputs):
                assert inputs["attention_mask"].ndim == 4
                torch.testing.assert_close(
                    hidden.squeeze(-1), inputs["input_ids"].float()
                )
                return (
                    layout.read(hidden, device)
                    if layout is not None
                    else hidden[torch.arange(len(lengths)), lengths - 1]
                )

        lengths = torch.tensor([len(row["input_ids"]) for row in rows])
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(row["input_ids"]) for row in rows], batch_first=True
        )
        mask = torch.arange(ids.shape[1]) < lengths[:, None]
        prefixes = torch.tensor([row["prefix_length"] for row in rows])
        for layout in (None, packed):
            actual = read_hidden(
                Decoder(),
                ids,
                mask,
                lengths,
                prefixes,
                device,
                attention="blocks",
                packed=layout,
                readout=InputReadout(),
            )
            self.assertEqual(actual.flatten().tolist(), [1.0, 21.0, 3.0])

    @unittest.skipUnless(find_spec("flash_attn"), "install flash-attn")
    def test_flash_blocks_matches_sdpa_with_checkpointing(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("FlashAttention requires an Ampere or newer CUDA device")
        device = torch.device("cuda:0")
        register_flash_blocks(device)
        torch.manual_seed(73)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
        )
        cfg._attn_implementation = "sdpa"
        sdpa = Qwen2Model(copy.deepcopy(cfg)).to(device=device, dtype=torch.bfloat16)
        cfg._attn_implementation = FLASH_BLOCKS_BACKEND
        flash = Qwen2Model(cfg).to(device=device, dtype=torch.bfloat16)
        flash.load_state_dict(sdpa.state_dict())
        rows = [
            {
                "input_ids": [7, 8, 9, 1, 2, 3],
                "prefix_length": 3,
                "material_id": 1,
                "type": "choice",
                "num_options": 3,
                "target": 1,
            },
            {
                "input_ids": [7, 8, 9, 21, 19],
                "prefix_length": 3,
                "material_id": 1,
                "type": "choice",
                "num_options": 3,
                "target": 0,
            },
            {
                "input_ids": [23, 24, 13, 11],
                "prefix_length": 2,
                "material_id": 2,
                "type": "choice",
                "num_options": 2,
                "target": 1,
            },
        ]
        head = torch.randn(3, 128, device=device) / 128**0.5
        batch = collate(rows, 0)
        packed = pack_inputs(rows, 0, "blocks", 16)
        for name in ("question-last", "question-mean"):
            readout = resolve_readout(name)
            predictions = []
            for model in (sdpa, flash):
                model.zero_grad(set_to_none=True)
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                actual = decision_logits(
                    model,
                    head,
                    batch,
                    device,
                    readout=readout,
                    attention="blocks",
                    packed=packed,
                )
                decision_nll(*actual).sum().backward()
                predictions.append(actual[0].detach())
            torch.testing.assert_close(*predictions, atol=0.025, rtol=0.02)
            baseline = sdpa.layers[0].self_attn.q_proj.weight.grad.float().flatten()
            actual = flash.layers[0].self_attn.q_proj.weight.grad.float().flatten()
            self.assertGreater(
                torch.nn.functional.cosine_similarity(baseline, actual, dim=0).item(),
                0.995,
            )
            with torch.no_grad():
                independent = decision_logits(
                    flash, head, batch, device, readout=readout, attention="blocks"
                )[0]
                torch.testing.assert_close(
                    independent, predictions[1], atol=0.01, rtol=0.01
                )
                changed = [{**rows[0], "input_ids": [7, 8, 9, 30, 31, 32]}, *rows[1:]]
                other = decision_logits(
                    flash,
                    head,
                    collate(changed, 0),
                    device,
                    readout=readout,
                    attention="blocks",
                    packed=pack_inputs(changed, 0, "blocks", 16),
                )[0]
                torch.testing.assert_close(
                    other[1:], predictions[1][1:], atol=0, rtol=0
                )

    def test_causal_backends_without_varlen_support_keep_sdpa(self):
        from unittest.mock import patch
        from puzuo.training.performance import training_backend

        options = dict(
            automatic_options=["attention_backend"],
            backbone_tuning="lora",
            attention_backend="sdpa",
            bf16_autocast=True,
        )
        for model_type in (
            "qwen3_5",
            "qwen3_5_text",
            "mistral",
            "phi3",
            "gemma3_text",
            "qwen3_moe",
        ):
            plan = SimpleNamespace(
                profile={"model_type": model_type},
                template=SimpleNamespace(attention="causal"),
            )
            with (
                self.subTest(model_type=model_type),
                patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            ):
                self.assertEqual(
                    training_backend(plan, options, torch.device("cuda:0")),
                    ("sdpa", True),
                )

    @unittest.skipUnless(find_spec("flash_attn"), "install flash-attn")
    def test_bidirectional_varlen_preserves_joint_logits_loss_and_gradients(self):
        from puzuo.core.backbones import BIDIRECTIONAL_VARLEN
        from puzuo.training.performance import training_backend

        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[
            0
        ] not in (8, 9):
            self.skipTest("variable-length backend requires a supported GPU")
        device = torch.device("cuda:0")
        rows = [
            {
                "input_ids": ids,
                "num_options": 2,
                "target": i % 2,
                "type": "choice",
                "origin": {"line": group},
                "joint_chunk": 0,
                "question_position": position,
            }
            for i, (group, ids, position) in enumerate(
                [(0, [2, 3, 4, 5, 6], 2), (0, [2, 3, 4, 5, 6], 4), (1, [7, 8, 9], 2)]
            )
        ]
        batch = collate(rows, 0)
        readout = resolve_readout("question-anchor")
        options = dict(
            automatic_options=["attention_backend"],
            backbone_tuning="full",
            attention_backend="sdpa",
            bf16_autocast=True,
        )
        for config_class, model_class in (
            (Qwen2Config, Qwen2Model),
            (Qwen3Config, Qwen3Model),
            (LlamaConfig, LlamaModel),
            (BertConfig, BertModel),
        ):
            with self.subTest(model=model_class.__name__):
                torch.manual_seed(73)
                cfg = config_class(
                    vocab_size=64,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=32,
                    use_cache=False,
                    hidden_dropout_prob=0.0,
                    attention_probs_dropout_prob=0.0,
                )
                cfg._attn_implementation = "sdpa"
                baseline = model_class(copy.deepcopy(cfg)).to(device)
                plan = SimpleNamespace(
                    profile={"model_type": cfg.model_type},
                    template=SimpleNamespace(attention="bidirectional"),
                    backbone_config=cfg,
                )
                backend, amp = training_backend(plan, options, device)
                self.assertEqual((backend, amp), (BIDIRECTIONAL_VARLEN, True))
                cfg._attn_implementation = backend
                optimized = model_class(cfg).to(device)
                optimized.load_state_dict(baseline.state_dict())
                optimized.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                results = []
                head = torch.nn.Linear(128, 2, bias=False, device=device)
                for model in (baseline, optimized):
                    logits, counts, targets = decision_logits(
                        model,
                        head,
                        batch,
                        device,
                        readout=readout,
                        attention="bidirectional",
                        bf16_autocast=True,
                    )
                    loss = decision_nll(logits, counts, targets).mean()
                    loss.backward()
                    projection = (
                        model.encoder.layer[0].attention.self.query
                        if model_class is BertModel
                        else model.layers[0].self_attn.q_proj
                    )
                    gradient = projection.weight.grad.float().flatten()
                    results.append((logits.detach(), loss.detach(), gradient))
                z, loss, grad = results[0]
                z2, loss2, grad2 = results[1]
                torch.testing.assert_close(z, z2, rtol=0.04, atol=0.015)
                torch.testing.assert_close(loss, loss2, rtol=0.04, atol=0.015)
                self.assertGreater(
                    torch.nn.functional.cosine_similarity(grad, grad2, dim=0).item(),
                    0.995,
                )
                rows2 = [*rows[:2], {**rows[2], "input_ids": [12, 13, 14]}]
                with torch.no_grad():
                    altered = decision_logits(
                        optimized,
                        head,
                        collate(rows2, 0),
                        device,
                        readout=readout,
                        attention="bidirectional",
                        bf16_autocast=True,
                    )[0]
                torch.testing.assert_close(z2[:2], altered[:2], rtol=0, atol=0)

    @unittest.skipUnless(find_spec("flash_attn"), "install flash-attn")
    def test_causal_varlen_matches_logits_loss_and_gradients_with_fp32_master(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[
            0
        ] not in (8, 9):
            self.skipTest("variable-length backend requires a supported GPU")
        device = torch.device("cuda:0")
        for config_class, model_class in (
            (Qwen3Config, Qwen3Model),
            (LlamaConfig, LlamaModel),
        ):
            with self.subTest(model=model_class.__name__):
                self.check_causal_varlen(device, config_class, model_class)

    def check_causal_varlen(self, device, config_class, model_class):
        from puzuo.training.performance import training_backend
        from puzuo.core.backbones import CAUSAL_VARLEN

        torch.manual_seed(73)
        cfg = config_class(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            use_cache=False,
        )
        cfg._attn_implementation = "sdpa"
        baseline = model_class(copy.deepcopy(cfg)).to(device)
        plan = SimpleNamespace(
            profile={"model_type": cfg.model_type},
            template=SimpleNamespace(attention="causal"),
            backbone_config=cfg,
        )
        options = dict(
            automatic_options=["attention_backend", "bf16_autocast"],
            backbone_tuning="full",
            attention_backend="sdpa",
            bf16_autocast=False,
        )
        backend, amp = training_backend(plan, options, device)
        self.assertEqual((backend, amp), (CAUSAL_VARLEN, True))
        cfg._attn_implementation = backend
        optimized = model_class(cfg).to(device)
        optimized.load_state_dict(baseline.state_dict())
        optimized.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        rows = [
            {
                "input_ids": ids,
                "material_id": material,
                "num_options": 2,
                "target": 0,
                "type": "choice",
            }
            for ids, material in (([2, 3, 4, 5], 1), ([2, 3, 6], 1), ([11, 12], 2))
        ]
        batch = collate(rows, 0)
        head = torch.randn(2, 128, device=device) / 128**0.5
        readout = resolve_readout("question-mean")
        packed = pack_inputs(rows, 0, "causal", 32)
        self.assertIsNotNone(packed)
        for pack in (None, packed):
            records = []
            for model in (baseline, optimized):
                model.zero_grad(set_to_none=True)
                result = decision_logits(
                    model,
                    head,
                    batch,
                    device,
                    readout=readout,
                    bf16_autocast=True,
                    packed=pack,
                )
                loss = decision_nll(*result).mean()
                loss.backward()
                grad = torch.cat(
                    [p.grad.flatten() for p in model.parameters() if p.grad is not None]
                )
                records.append((result[0].detach(), loss.detach(), grad))
            (z, loss, g), (z2, loss2, g2) = records
            torch.testing.assert_close(z, z2, rtol=0.04, atol=0.03)
            torch.testing.assert_close(loss, loss2, rtol=0.04, atol=0.015)
            self.assertGreater(
                torch.nn.functional.cosine_similarity(g, g2, dim=0).item(), 0.995
            )

    def test_temperature_fits_probabilities_independently_of_the_training_loss(self):
        class PenaltyTask(CategoricalTask):
            def loss(self, logits, counts, targets):
                return logits.square().mean(dim=-1)

        class ReversedProbabilities(PenaltyTask):
            def probabilities(self, logits, counts):
                return super().probabilities(-logits, counts)

        class NoCalibration(PenaltyTask):
            calibratable = False

        logits = torch.tensor([[2.0, 0.0]])
        counts = torch.tensor([2])
        targets = torch.tensor([[True, False]])
        data = (logits, counts, targets, ["example"])
        penalty = PenaltyTask()
        self.assertAlmostEqual(
            fit_temperatures(data, {"example": penalty})["example"], 0.1
        )
        self.assertAlmostEqual(
            fit_temperatures(data, {"example": ReversedProbabilities()})["example"],
            10.0,
        )
        self.assertEqual(fit_temperatures(data, {"example": NoCalibration()}), {})
        self.assertAlmostEqual(
            penalty.metrics(logits, counts, targets)["nll"],
            decision_nll(logits, counts, targets).item(),
        )

    def test_ordinal_distance(self):
        options = torch.tensor([4, 4])
        correct = torch.tensor([[True, False, False, False]] * 2)
        scores = torch.tensor([[0.0, 20.0, 0.0, 0.0], [0.0, 0.0, 0.0, 20.0]])
        nearby, far = ordinal_loss(scores, options, correct)
        self.assertTrue(0 < nearby < far)

    def test_consistency_aligns_candidate_positions(self):
        one = torch.tensor([[1.0, 3.0, 2.0, -1.0]], requires_grad=True)
        two = torch.tensor([[2.0, -1.0, 3.0, 1.0]], requires_grad=True)
        loss = choice_consistency_loss(
            one, two, torch.tensor([4]), torch.tensor([[3, 2, 0, 1]])
        )
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-7, rtol=0)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(one.grad).all())
        self.assertTrue(torch.isfinite(two.grad).all())

    def test_shared_sampler_matches_stream_widths_and_separates_long_outliers(self):
        groups = [[100, 102, 890], [98, 103, 900], [910], [920]]
        rows = SimpleNamespace(
            metadata=[
                RowInfo(n, "choice", None, material, 0, shared_prefix_length=90)
                for material, group in enumerate(groups)
                for n in group
            ]
        )
        config = dict(
            batch_size=4,
            shared_prefix_training=True,
            attention_backend="sdpa",
            shared_prefix_max_tokens=256,
        )
        batches = training_batches(rows, config, 42, 0, 1)
        self.assertEqual(
            {frozenset(b) for b in batches},
            {frozenset([0, 1, 3, 4]), frozenset([2, 5, 6, 7])},
        )

        # Length-matched questions from different materials should stay together
        # when their own material would only save one token.
        rows.metadata = [
            RowInfo(n, "choice", None, i % 4, 0, shared_prefix_length=1)
            for i, n in enumerate([100, 101, 102, 103, 200, 201, 202, 203])
        ]
        batches = training_batches(
            rows, {**config, "shared_prefix_max_tokens": 4096}, 42, 0, 1
        )
        self.assertEqual(
            {frozenset(b) for b in batches},
            {frozenset(range(4)), frozenset(range(4, 8))},
        )

    def test_shared_sampler_reproducibility_token_budget_and_distributed_coverage(self):
        rows = SimpleNamespace(
            metadata=[
                RowInfo(20 + i % 83, "choice", None, i // 3, 0, shared_prefix_length=15)
                for i in range(405)
            ]
        )
        for size, limit in [(3, 200), (4, 65), (8, 8192), (1, 32)]:
            config = dict(
                batch_size=size,
                max_batch_tokens=limit,
                keep_all_examples=True,
                shared_prefix_training=True,
                attention_backend="sdpa",
                shared_prefix_max_tokens=128,
            )
            ranks = [training_batches(rows, config, 42, rank, 3) for rank in range(3)]
            self.assertEqual(len(set(map(len, ranks))), 1)
            batches = [b for rank in ranks for b in rank]
            self.assertEqual(
                sorted(i for b in batches for i in b), list(range(len(rows.metadata)))
            )
            self.assertTrue(
                all(
                    len(b) <= size
                    and (
                        len(b) == 1
                        or max(rows.metadata[i].length for i in b) * len(b) <= limit
                    )
                    for b in batches
                )
            )
            self.assertEqual(training_batches(rows, config, 42, 1, 3), ranks[1])
            self.assertNotEqual(training_batches(rows, config, 43, 1, 3), ranks[1])

    def test_packing_decision_accounts_for_dense_attention_width(self):
        def batch(prefix, tails, backend="sdpa"):
            rows = [
                dict(
                    input_ids=prefix + tail,
                    material_id=1,
                    type="noul",
                    num_options=2,
                    target=0,
                    prefix_length=len(prefix),
                )
                for tail in tails
            ]
            return collate_training(
                rows,
                0,
                None,
                attention="blocks",
                shared_prefix_limit=256,
                attention_backend=backend,
            )

        tails = [[2] * 12, [3] * 12]
        self.assertIsNotNone(batch([1] * 32, tails).packed)
        self.assertIsNone(batch([1], tails).packed)
        self.assertIsNotNone(batch([1], tails, "flash_attention_2").packed)
        self.assertIsNone(batch([1], tails[:1]).packed)

    def test_packed_mean_handles_identical_rows_empty_tails_and_split_groups(self):
        data = [[1, 2, 3], [7, 8], [1, 2], [7, 8], [1, 2, 4, 5]]
        rows = [
            dict(input_ids=ids, material_id=ids[0], target=0, num_options=2)
            for ids in data
        ]
        packed = pack_inputs(rows, 0, "causal", 4)
        embedding = torch.randn(9, 7)
        mean = packed.mean(embedding[packed.ids], torch.tensor(list(map(len, data))))
        torch.testing.assert_close(
            mean, torch.stack([embedding[ids].mean(0) for ids in data])
        )
        torch.testing.assert_close(
            packed.read(embedding[packed.ids], "cpu"),
            embedding[[ids[-1] for ids in data]],
        )

    def test_shared_prefix_logits_and_gradients(self):
        torch.manual_seed(73)
        config = dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_dropout=0.0,
        )
        qwen2 = Qwen2Config(**config)
        qwen3 = Qwen3Config(**config, head_dim=8)
        llama = LlamaConfig(**config)
        qwen2._attn_implementation = qwen3._attn_implementation = (
            llama._attn_implementation
        ) = "sdpa"
        models = (Qwen2Model(qwen2), Qwen3Model(qwen3), LlamaModel(llama))
        head = torch.nn.Parameter(torch.randn(8, 32))
        device = torch.device("cpu")
        rows = [
            {
                "input_ids": [7, 8, 9, 1, 2, 3],
                "material_id": 1,
                "type": "choice",
                "num_options": 3,
                "target": [1, 2],
            },
            {
                "input_ids": [7, 8, 9, 21, 19],
                "material_id": 1,
                "type": "noul",
                "num_options": 2,
                "target": 0,
            },
            {
                "input_ids": [23, 24, 25, 9, 11],
                "material_id": 2,
                "type": "score",
                "num_options": 3,
                "target": 2,
            },
            {
                "input_ids": [23, 24, 25, 3, 4, 5, 6],
                "material_id": 2,
                "type": "noul",
                "num_options": 2,
                "target": 1,
            },
        ]
        routing = {"choice": [0, 1, 2], "noul": [3, 4], "score": [5, 6, 7]}
        for native, mode, name in product(
            models, ("causal", "prefix", "blocks"), ("question-mean", "question-last")
        ):
            with self.subTest(
                model_type=native.config.model_type, mode=mode, readout=name
            ):
                readout = resolve_readout(name)
                material = 0 if mode == "causal" else 3
                data = [{**row, "prefix_length": material} for row in rows]
                left, right = copy.deepcopy(native), copy.deepcopy(native)
                left_head, right_head = copy.deepcopy(head), copy.deepcopy(head)
                batch = collate(data, 0, routing)
                packed = pack_inputs(data, None, mode, 32)
                a = decision_logits(
                    left, left_head, batch, device, attention=mode, readout=readout
                )
                b = decision_logits(
                    right,
                    right_head,
                    batch,
                    device,
                    attention=mode,
                    packed=packed,
                    readout=readout,
                )
                torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(decision_nll(*a), decision_nll(*b))
                decision_nll(*a).sum().backward()
                decision_nll(*b).sum().backward()
                for before, after in zip(
                    left.parameters(), right.parameters(), strict=True
                ):
                    torch.testing.assert_close(
                        before.grad, after.grad, atol=2e-4, rtol=2e-5
                    )
                torch.testing.assert_close(
                    left_head.grad, right_head.grad, atol=1e-5, rtol=1e-5
                )
                self.assertLess(packed.tokens, int(batch[2].sum()))

    def test_qwen3_attention_visibility(self):
        torch.manual_seed(77)
        config = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        config._attn_implementation = "sdpa"
        model = Qwen3Model(config).eval()
        # All rows share the same layout. Rows 1 and 2 each change one later token.
        ids = torch.tensor(
            [[7, 8, 9, 1, 2, 3], [7, 8, 19, 1, 2, 3], [7, 8, 9, 1, 2, 13]]
        )
        mask = torch.ones_like(ids, dtype=torch.bool)
        prefixes = torch.tensor([3, 3, 3])
        for mode in ("causal", "prefix", "blocks"):
            with self.subTest(mode=mode), torch.no_grad():
                allowed = attention_mask(mask, prefixes, mode)
                hidden = model(
                    input_ids=ids, attention_mask=allowed, use_cache=False
                ).last_hidden_state
                self.assertEqual(
                    torch.allclose(hidden[0, 0], hidden[1, 0]), mode == "causal"
                )
                self.assertEqual(
                    torch.allclose(hidden[0, 3], hidden[2, 3]), mode != "blocks"
                )
                torch.testing.assert_close(hidden[0, :3], hidden[2, :3])

    @staticmethod
    def qwen35_decoder():
        from transformers import AutoModel, Qwen3_5TextConfig

        torch.manual_seed(73)
        config = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            head_dim=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention"] * 2,
            attention_dropout=0.0,
        )
        return AutoModel.from_config(config, attn_implementation="sdpa")

    def test_qwen35_attention_visibility(self):
        from puzuo.core.backbones import QWEN35_BACKBONE

        model = self.qwen35_decoder().eval()
        ids = torch.tensor(
            [[7, 8, 9, 1, 2, 3], [7, 8, 19, 1, 2, 3], [7, 8, 9, 1, 2, 13]]
        )
        mask = torch.ones_like(ids, dtype=torch.bool)
        prefixes = torch.tensor([3, 3, 3])
        for mode in ("causal", "prefix", "blocks"):
            with self.subTest(mode=mode), torch.no_grad():
                lengths = torch.full((ids.shape[0],), ids.shape[1])
                batch = BackboneBatch(ids, mask, lengths, prefixes, ids.device, mode)
                hidden = QWEN35_BACKBONE.forward_hidden(model, batch)
                if mode == "causal":
                    native = model(
                        input_ids=ids, attention_mask=mask, use_cache=False
                    ).last_hidden_state
                    torch.testing.assert_close(hidden, native, atol=0, rtol=0)
                self.assertEqual(
                    torch.allclose(hidden[0, 0], hidden[1, 0]), mode == "causal"
                )
                self.assertEqual(
                    torch.allclose(hidden[0, 3], hidden[2, 3]), mode != "blocks"
                )
                torch.testing.assert_close(hidden[0, :3], hidden[2, :3])

    def test_qwen35_packed_matches_independent_logits_loss_and_gradients(self):
        from peft import LoraConfig, get_peft_model

        decoder = self.qwen35_decoder()
        baseline = get_peft_model(
            decoder,
            LoraConfig(
                r=2,
                target_modules=["in_proj_qkv", "in_proj_b", "o_proj", "up_proj"],
                init_lora_weights=False,
            ),
        )
        head = torch.nn.Linear(32, 3)
        device = torch.device("cpu")
        material = [7, 8, 9] * 22
        rows = [
            {
                "input_ids": material + [1, 2, 3],
                "prefix_length": len(material),
                "material_id": 1,
                "target": 1,
            },
            {"input_ids": [22, 21], "prefix_length": 1, "material_id": 2, "target": 2},
            {
                "input_ids": material + [4],
                "prefix_length": len(material),
                "material_id": 1,
                "target": 0,
            },
            {
                "input_ids": [22, 20, 19],
                "prefix_length": 1,
                "material_id": 2,
                "target": 2,
            },
        ]
        rows = [dict(row, num_options=3) for row in rows]
        for mode, name in product(
            ("prefix", "blocks"), ("question-mean", "question-last")
        ):
            with self.subTest(mode=mode, readout=name):
                readout = resolve_readout(name)
                separate, shared = copy.deepcopy(baseline), copy.deepcopy(baseline)
                shared.get_base_model().gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                left_head, right_head = copy.deepcopy(head), copy.deepcopy(head)
                packed = pack_inputs(rows, 0, mode, 128)
                independent = [
                    decision_logits(
                        separate,
                        left_head,
                        collate([row], 0),
                        device,
                        readout=readout,
                        attention=mode,
                    )
                    for row in rows
                ]
                logits, *labels = [
                    torch.cat(parts) for parts in zip(*independent, strict=True)
                ]
                batched = decision_logits(
                    separate,
                    left_head,
                    collate(rows, 0),
                    device,
                    readout=readout,
                    attention=mode,
                )[0]
                actual = decision_logits(
                    shared,
                    right_head,
                    collate(rows, 0),
                    device,
                    readout=readout,
                    attention=mode,
                    packed=packed,
                )
                torch.testing.assert_close(logits, batched, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(logits, actual[0], atol=1e-6, rtol=1e-5)
                expected_loss, actual_loss = (
                    decision_nll(logits, *labels).sum(),
                    decision_nll(*actual).sum(),
                )
                torch.testing.assert_close(expected_loss, actual_loss)
                expected_loss.backward()
                actual_loss.backward()
                for (name, before), (_, after) in zip(
                    separate.named_parameters(), shared.named_parameters(), strict=True
                ):
                    if before.requires_grad:
                        self.assertIsNotNone(before.grad, name)
                        torch.testing.assert_close(
                            before.grad, after.grad, atol=5e-6, rtol=1e-5, msg=name
                        )
                for before, after in zip(
                    left_head.parameters(), right_head.parameters(), strict=True
                ):
                    torch.testing.assert_close(before.grad, after.grad)
                self.assertLess(
                    packed.tokens, sum(len(row["input_ids"]) for row in rows)
                )
                with torch.no_grad():
                    changed = [
                        {**rows[0], "input_ids": material + [30, 31, 32]},
                        *rows[1:],
                    ]
                    outputs = decision_logits(
                        shared,
                        right_head,
                        collate(changed, 0),
                        device,
                        readout=readout,
                        attention=mode,
                        packed=pack_inputs(changed, 0, mode, 128),
                    )[0]
                    self.assertFalse(torch.allclose(outputs[0], actual[0][0]))
                    torch.testing.assert_close(
                        outputs[1:], actual[0][1:], atol=1e-6, rtol=1e-5
                    )
