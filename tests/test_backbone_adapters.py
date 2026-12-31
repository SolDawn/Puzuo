"""Local checkpoints exercise the real Transformers implementations offline."""

import tempfile
import torch
import unittest
from transformers import AutoConfig, AutoModel
from component_matrix import EXTRA_FAMILIES
from puzuo.core.attention import BackboneBatch
from puzuo.core.backbones import resolve_backbone, backbone_adapter, load_backbone


class BackboneTests(unittest.TestCase):
    def test_local_backbone_roundtrip(self):
        for family in EXTRA_FAMILIES:
            with self.subTest(family=family), torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                self.roundtrip(family)

    def test_composite_qwen35_moe_preserves_each_text_weight(self):
        from transformers import AutoModelForImageTextToText

        config = AutoConfig.for_model(
            "qwen3_5_moe",
            text_config=dict(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                pad_token_id=1,
                **EXTRA_FAMILIES["qwen3_5_moe_text"],
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                num_heads=4,
                out_hidden_size=32,
                intermediate_size=64,
                num_position_embeddings=32,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            original = AutoModelForImageTextToText.from_config(config).eval().cpu()
            original.save_pretrained(directory)
            text, _ = resolve_backbone(directory, "causal")
            loaded = load_backbone(
                directory,
                torch.device("cpu"),
                text,
                attention="causal",
                full_precision=True,
            )
            self.assertFalse(loaded.use_kernels)
            torch.testing.assert_close(
                original.model.language_model.state_dict(), loaded.state_dict()
            )

    def roundtrip(self, family):
        kwargs = dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            pad_token_id=1,
        )
        kwargs.update(EXTRA_FAMILIES[family])
        config = AutoConfig.for_model(family, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            orig = AutoModel.from_config(config).eval()
            orig.save_pretrained(directory)
            mode = "causal" if family.startswith("qwen") else "bidirectional"
            config, _ = resolve_backbone(directory, mode)
            adapter = backbone_adapter(family)
            adapter.validate_lora_targets(config, list(adapter.lora_target_modules))
            model = load_backbone(
                directory,
                torch.device("cpu"),
                config,
                attention=mode,
                full_precision=True,
            ).eval()
            ids = torch.tensor([[9, 5, 7, 4], [4, 6, 7, 1]])
            mask = ids.ne(1)
            batch = BackboneBatch(
                ids,
                mask,
                mask.sum(1),
                torch.zeros(2, dtype=torch.long),
                torch.device("cpu"),
                mode,
            )
            x = adapter.forward_hidden(model, batch)
            if hasattr(adapter, "use_cpu_kernels"):
                adapter.use_cpu_kernels(orig)
            y = orig(**batch.forward_args).last_hidden_state
            torch.testing.assert_close(x, y)
            x.square().mean().backward()
            self.assertTrue(
                torch.isfinite(model.get_input_embeddings().weight.grad).all()
            )

    def test_encoder_shared_prefix_matches_separate_questions(self):
        from dataclasses import replace
        from puzuo.training.prefix import pack_inputs

        ids = torch.tensor([[7, 8, 9, 10, 11], [7, 8, 9, 12, 13]])
        rows = [
            {"input_ids": row, "prefix_length": 3, "material_id": 1}
            for row in ids.tolist()
        ]
        device = torch.device("cpu")
        for family in ("electra", "distilbert"):
            config = AutoConfig.for_model(
                family,
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_hidden_layers=2,
                **EXTRA_FAMILIES[family],
            )
            model = AutoModel.from_config(config, attn_implementation="sdpa").eval()
            adapter = backbone_adapter(family)
            weight = model.get_input_embeddings().weight
            for mode in ("prefix", "blocks"):
                with self.subTest(family=family, mode=mode):
                    batch = BackboneBatch(
                        ids,
                        ids.ne(0),
                        torch.tensor([5, 5]),
                        torch.tensor([3, 3]),
                        device,
                        mode,
                    )
                    packed = pack_inputs(rows, 0, mode, 16)
                    self.assertEqual(packed.tokens, 7)
                    separate = adapter.forward_hidden(model, batch)[:, -1]
                    joined = packed.read(
                        adapter.forward_hidden(model, replace(batch, packed=packed)),
                        device,
                    )
                    torch.testing.assert_close(joined, separate)
                    torch.testing.assert_close(
                        torch.autograd.grad(joined[:, 0].sum(), weight)[0],
                        torch.autograd.grad(separate[:, 0].sum(), weight)[0],
                        atol=2e-4,
                        rtol=2e-5,
                    )
