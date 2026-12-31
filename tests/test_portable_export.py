"""Offline end-to-end checks for the portable classifier ABI."""

from contextlib import redirect_stdout, redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from component_matrix import Case, make_fixture_models, write_recipe
from puzuo.cli import main
from puzuo.artifacts.formats import format_choices
from puzuo.core.discovery import available_components
from puzuo.core.catalog import BUNDLED_COMPONENTS
from puzuo.recipe.discovery import discover


class PortableTests(unittest.TestCase):
    def test_discovery_and_dashboard_reject_invalid_graphs(self):
        rows = list(available_components(BUNDLED_COMPONENTS))
        report = discover(rows, {"exporters": "hf", "heads": "ordinal"})
        self.assertFalse(report["ok"])
        self.assertIn("export.classifier", [d["code"] for d in report["diagnostics"]])
        compatible = discover(rows, {"exporters": "onnx"})["compatible"]
        self.assertIn("bert", compatible["backbones"])
        self.assertEqual(compatible["heads"], ["linear", "mlp"])
        spec = dict(
            readout="question-mean",
            components=dict(
                backbone=dict(profile=dict(model_type="bert")),
                head=dict(type="linear", graph=dict(network={"output": "encoder"})),
            ),
        )
        choices = {r["name"]: r for r in format_choices(rows, {"decision": spec})}
        self.assertIn("merged", choices["hf"]["reason"])
        self.assertIsNone(choices["merged"]["reason"])

    def test_portable_encoder_roundtrips(self):
        import torch
        from transformers import AutoModelForSequenceClassification

        with (
            TemporaryDirectory() as tmp,
            patch.dict(
                os.environ, {"PUZUO_CACHE": tmp + "/cache", "CUDA_VISIBLE_DEVICES": ""}
            ),
        ):
            root = Path(tmp)
            make_fixture_models(root)
            formats = ["hf"]
            if find_spec("onnx") and find_spec("onnxruntime"):
                formats.append("onnx")
            for family, mode in [
                ("bert", "prefix"),
                ("roberta", "blocks"),
                ("xlm-roberta", "prefix"),
                ("distilbert", "prefix"),
                ("electra", "prefix"),
                ("bert", "bidirectional"),
                ("qwen3", "causal"),
            ]:
                joint = mode == "bidirectional"
                recipe = Case(
                    f"{family}-{mode}",
                    family,
                    dict(
                        question_layout="joint" if joint else "independent",
                        backbone={"attention": mode},
                        head={"name": "mlp", "hidden_size": 9},
                        readout="question-anchor" if joint else "question-mean",
                        projector=[
                            {"name": "linear", "output_size": 12},
                            "rmsnorm" if family == "bert" else "layernorm",
                            "dropout",
                        ],
                    ),
                )
                path = write_recipe(root, recipe)
                self.cli("train", path)
                run = root / "outputs" / recipe.name / "v1"
                for fmt in formats:
                    with self.subTest(family=family, mode=mode, fmt=fmt):
                        self.cli("export", run, "--format", fmt, "--verify")
                        bundle = run / ("export-" + fmt)
                        package = bundle / fmt
                        report = json.loads(
                            (bundle / "reports/verification.json").read_text()
                        )
                        self.assertTrue(report["passed"])
                        self.assertEqual(report["export"]["engine"], fmt)
                        interface = json.loads((package / "interface.json").read_text())
                        self.assertLessEqual(interface["probe_max_logit_error"], 1e-3)
                        if fmt == "hf":
                            classifier = (
                                AutoModelForSequenceClassification.from_pretrained(
                                    package,
                                    trust_remote_code=True,
                                    local_files_only=True,
                                )
                            )
                            ids = torch.full((2, 6), 3, dtype=torch.long)
                            kwargs = {}
                            if mode in ("prefix", "blocks"):
                                kwargs["prefix_lengths"] = torch.tensor([1, 4])
                            if joint:
                                kwargs["anchors"] = torch.tensor(
                                    [[0, 2], [0, 4], [1, 5]]
                                )
                            result = classifier(
                                input_ids=ids,
                                attention_mask=torch.ones_like(ids),
                                **kwargs,
                            ).logits
                            self.assertEqual(result.size(0), 3 if joint else 2)
                            self.assertTrue(torch.isfinite(result).all())

    def cli(self, *args):
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                main([*map(str, args), "--device", "cpu"])
            except SystemExit as exc:
                if exc.code:
                    self.fail(stream.getvalue()[-1400:])
