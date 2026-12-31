"""Offline checks for non-text streams, native Qwen3.5 and standalone tower exports."""

from pathlib import Path
import json
import tempfile
import unittest

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText

from puzuo.core.catalog import BUNDLED_COMPONENTS, default_plugin
from puzuo.core.contracts import DiagnosticError
from puzuo.core.discovery import available_components
from puzuo.core.media import split_media
from puzuo.core.network import apply_layer
from puzuo.media import FeatureStream, image_input
from puzuo.recipe.network import declared_network, geometry, tower_inputs
from puzuo.recipe.pipeline import read_recipe
from puzuo.training.batching import DecisionBatch
from puzuo.training.retrieval import Pairs

ROOT = Path(__file__).resolve().parents[1] / "recipes"


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = list(available_components(BUNDLED_COMPONENTS))
        cls.sample = json.loads((ROOT / "vision-language/request.json").read_text())

    def test_rgb_inputs_are_explicit_and_never_tokenized(self):
        raw = read_recipe(ROOT / "image-retrieval/model.yaml")
        plan = declared_network(raw, self.catalog)
        state, media = split_media(plan["inputs"], self.sample["state"])
        self.assertEqual(set(state), {"caption"})
        self.assertEqual(set(media), {"picture"})
        transform = default_plugin("transforms", "rgb")
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "a.png"
            Image.new("RGB", (37, 13), "blue").save(file)
            images = transform.batch(
                [image_input(file), media["picture"]], {"size": 64}
            )
            self.assertEqual(tuple(images.shape), (2, 3, 64, 64))
            self.assertEqual(images[0, :, 0, 0].tolist(), [0, 0, 255])
            for value in (
                str(file),
                "https://host.test/image",
                "data:image/png;base64,!!!!",
                None,
            ):
                with self.assertRaisesRegex(ValueError, "state.image"):
                    split_media(plan["inputs"], dict(image=value))
        with self.assertRaisesRegex(ValueError, "requires state.image"):
            split_media(plan["inputs"], {})

    def test_media_geometry_and_native_restrictions(self):
        raw = read_recipe(ROOT / "image-retrieval/model.yaml")
        plan = declared_network(raw, self.catalog)
        entry, _ = tower_inputs(plan, "d")
        self.assertTrue(Path(entry["checkpoint"]).is_absolute())
        entry["profile"] = {"width": 2048}
        widths = geometry(
            plan, 512, [], lambda name: default_plugin("blocks", name).shape
        )
        self.assertEqual(
            (widths["picture"], widths["text"], widths["similarity"]), (2048, 512, 1)
        )
        native = read_recipe(ROOT / "vision-language/model.yaml")
        with self.assertRaisesRegex(ValueError, "before any interaction"):
            tower_inputs(declared_network(native, self.catalog), "decision")
        item = native["network"]["inputs"][0]
        for patch, message in [
            ({"source": "state"}, "state.<field>"),
            ({"checkpoint": "extra"}, "main multimodal"),
            ({"transform": {"name": "rgb", "size": 127}}, "divisible"),
            ({"encoder": "main"}, "modality encoder"),
            ({"transform": "unknown"}, "unknown"),
        ]:
            native["network"]["inputs"][0] = {**item, **patch}
            with self.assertRaisesRegex(DiagnosticError, message):
                declared_network(native, self.catalog)

    def test_static_discovery_pairs_transform_with_encoder(self):
        from puzuo.recipe.discovery import discover

        for selection in ({"encoders": ["qwen3_5-vision"]}, {"transforms": ["rgb"]}):
            result = discover(self.catalog, selection)
            self.assertTrue(result["ok"])
            self.assertEqual(result["compatible"]["layout"], ["independent"])
            self.assertNotIn("candidate-last", result["compatible"]["readouts"])
            plan = declared_network(result["example"], self.catalog)
            self.assertEqual(plan["inputs"][1]["modality"], "image")

    def test_workbench_rejects_wrong_native_checkpoint(self):
        from puzuo.dashboard.assembly import assembly_matches

        raw = read_recipe(ROOT / "vision-language/model.yaml")
        result = assembly_matches(
            self.catalog, {"backbones": "bert", "types": ["matching"]}, raw, width=512
        )
        self.assertFalse(result["ok"])
        self.assertIn("qwen3_5", str(result["conflicts"]))
        correct = assembly_matches(
            self.catalog,
            {"backbones": "qwen3_5", "types": ["matching"]},
            raw,
            width=2048,
        )
        self.assertTrue(correct["ok"], correct["conflicts"])

    def test_media_metadata_and_gradient(self):
        positions = torch.arange(3).view(1, 3, 1)
        tokens = torch.randn(1, 3, 8, requires_grad=True)
        stream = FeatureStream(
            tokens, torch.tensor([[True, True, False]]), "image", positions
        )

        class Spatial(torch.nn.Module):
            def forward_streams(self, sources):
                x = sources[0]
                return FeatureStream(
                    x.tokens + x.positions, x.mask, x.modality, x.positions
                )

        output = apply_layer(Spatial(), (stream,), 8, "block")
        self.assertIs(output.positions, positions)
        output.tokens.sum().backward()
        self.assertEqual(tokens.grad[0, 2].abs().sum().item(), 0)
        self.assertEqual(tokens.grad[0, 1].sum().item(), 8)

    def test_image_retrieval_keys(self):
        batch = DecisionBatch(
            (
                torch.tensor([[3], [5], [6]]),
                None,
                None,
                None,
                torch.tensor([[0, 1], [1, 0], [0, 1]]),
            )
        )
        batch.stream_lengths = torch.tensor([[1, 0]] * 3)
        batch.media = [{"picture": v} for v in ("a", "a", "b")]
        pairs = Pairs(torch.randn(3, 4), torch.randn(3, 4), batch, 0, "picture")
        self.assertEqual(pairs.documents.tolist(), [True, False, True])
        self.assertEqual(pairs.positive[0].tolist(), [True, True, False])

    @torch.inference_mode()
    def test_native_matches_transformers_and_export(self):
        config = AutoConfig.for_model(
            "qwen3_5",
            image_token_id=103,
            vision_start_token_id=104,
            vision_end_token_id=105,
            text_config=dict(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                num_hidden_layers=1,
                layer_types=["full_attention"],
                pad_token_id=1,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 10000,
                    "partial_rotary_factor": 1.0,
                    "mrope_section": [2, 1, 1],
                },
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                num_heads=4,
                patch_size=16,
                temporal_patch_size=2,
                spatial_merge_size=2,
                out_hidden_size=32,
                intermediate_size=64,
                num_position_embeddings=16,
            ),
        )
        encoder = default_plugin("encoders", "qwen3_5-vision")
        original = (
            AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa")
            .eval()
            .model
        )
        with tempfile.TemporaryDirectory() as tmp:
            from safetensors.torch import save_file

            path = Path(tmp)
            config.save_pretrained(path)
            save_file(
                {
                    "model.visual." + k: v
                    for k, v in original.visual.state_dict().items()
                },
                str(path / "vision.safetensors"),
            )
            (path / "preprocessor_config.json").write_text(
                json.dumps(
                    dict(
                        image_mean=[0.5] * 3,
                        image_std=[0.5] * 3,
                        patch_size=16,
                        temporal_patch_size=2,
                        merge_size=2,
                    )
                )
            )
            profile = encoder.profile(path, {}, {"options": {"size": 64}})
            tower = encoder.load(path, profile, torch.device("cpu"), False)
            images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
            features = encoder.encode(tower, images, profile)
            ids = torch.tensor(
                [
                    [104, 103, 103, 103, 103, 105, 56, 78],
                    [104, 103, 103, 103, 103, 105, 72, 1],
                ]
            )
            mask = ids != 1
            joint = encoder.integrate(
                original.language_model, features, ids[:, 6:], mask[:, 6:], profile
            )
            x = (images.float() - 127.5) / 127.5
            patches = (
                x.unfold(2, 16, 16)
                .unfold(3, 16, 16)
                .reshape(2, 3, 2, 2, 2, 2, 16, 16)
                .permute(0, 2, 4, 3, 5, 1, 6, 7)
            )
            pixels = (
                patches.unsqueeze(6)
                .repeat(1, 1, 1, 1, 1, 1, 2, 1, 1)
                .flatten(5)
                .reshape(-1, 1536)
            )
            expected = original(
                input_ids=ids,
                attention_mask=mask,
                mm_token_type_ids=(ids == 103).int(),
                image_grid_thw=torch.tensor([[1, 4, 4]] * 2),
                pixel_values=pixels,
                use_cache=False,
            )
            torch.testing.assert_close(
                joint.tokens[mask], expected.last_hidden_state[mask]
            )
            encoder.save(tower, path)
            (path / "vision.safetensors").unlink()
            loaded = encoder.load(path, profile, torch.device("cpu"), True)
            torch.testing.assert_close(
                features.tokens, encoder.encode(loaded, images, profile).tokens
            )
