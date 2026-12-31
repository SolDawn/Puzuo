"""Check grouped supervision, question-ID mapping, and exported joint prediction."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from puzuo.cli import main


class JointLayoutTests(unittest.TestCase):
    def test_joint_visibility_across_builtin_backbones(self):
        import torch
        from transformers import AutoModel
        from component_matrix import make_fixture_models
        from puzuo.core.attention import BackboneBatch
        from puzuo.core.backbones import BUILTINS, resolve_backbone_profile

        with (
            TemporaryDirectory() as work,
            torch.random.fork_rng(devices=[]),
            torch.no_grad(),
        ):
            torch.manual_seed(73)
            root = Path(work)
            make_fixture_models(root)
            tested_adapters = set()
            for base in sorted(root.iterdir()):
                config, profile, adapter = resolve_backbone_profile(base)
                tested_adapters.add(adapter)
                with self.subTest(model=profile["model_type"]):
                    model = AutoModel.from_config(
                        config, attn_implementation="sdpa"
                    ).eval()
                    # Row 1 changes a later question. Row 2 changes only padding.
                    ids = torch.tensor(
                        [[5, 6, 7, 8, 0], [5, 6, 7, 9, 0], [5, 6, 7, 8, 10]]
                    )
                    lengths = torch.tensor([4, 4, 4])
                    mask = torch.arange(ids.shape[1])[None, :] < lengths[:, None]
                    for mode in ("causal", "bidirectional"):
                        if mode not in profile["attention_modes"]:
                            continue  # Encoders offer no causal mode.
                        adapter.validate(config, mode, False)
                        batch = BackboneBatch(
                            ids,
                            mask,
                            lengths,
                            torch.zeros_like(lengths),
                            ids.device,
                            mode,
                        )
                        hidden = adapter.forward_hidden(model, batch)
                        self.assertEqual(
                            torch.allclose(hidden[0, 1], hidden[1, 1]), mode == "causal"
                        )
                        torch.testing.assert_close(hidden[0, :4], hidden[2, :4])
            self.assertEqual(
                tested_adapters,
                {
                    a
                    for a in BUILTINS.values()
                    if not getattr(a, "embedding_only", False)
                },
            )

    def test_causal_chunk_cache_matches_full_forward_on_supported_backbones(self):
        from types import SimpleNamespace

        import torch
        from transformers import AutoModel
        from component_matrix import make_fixture_models
        from puzuo.core.attention import BackboneBatch
        from puzuo.core.backbones import resolve_backbone_profile
        from puzuo.core.joint import causal_chunk_states

        # The first three chunks share four tokens. The next pair starts a new prefix.
        sequences = [
            [4, 5, 6, 7, 8, 9],
            [4, 5, 6, 7, 10],
            [4, 5, 6, 7, 11, 12],
            [1, 2, 3, 4],
            [1, 2, 3, 5],
            [8, 9],
        ]
        chunks = [{"q": SimpleNamespace(input_ids=ids)} for ids in sequences]
        device = torch.device("cpu")
        with TemporaryDirectory() as work, torch.inference_mode():
            root = Path(work)
            make_fixture_models(root)
            for path in sorted(root.iterdir()):
                config, _, adapter = resolve_backbone_profile(path)
                model = AutoModel.from_pretrained(
                    path, config=config, attn_implementation="sdpa"
                ).eval()
                if not adapter.supports_joint_prefix_cache(model.config):
                    continue  # Some backbones do not reuse the causal cache.
                with self.subTest(model=config.model_type):
                    with patch.object(
                        adapter, "cached_forward", wraps=adapter.cached_forward
                    ) as forward:
                        outputs = list(
                            causal_chunk_states(chunks, model, adapter, device)
                        )
                    lengths = (
                        [6, 3, 4, 1]
                        if adapter.pack_cached_tails
                        else [4, 2, 1, 2, 3, 1, 1]
                    )
                    self.assertEqual(
                        [call.args[1].shape[1] for call in forward.call_args_list],
                        lengths,
                    )
                    self.assertEqual([chunk for chunk, _ in outputs], chunks)
                    self.assertIsNone(outputs[-1][1])
                    for chunk, hidden in outputs[:-1]:
                        ids = torch.tensor([chunk["q"].input_ids])
                        batch = BackboneBatch(
                            ids,
                            torch.ones_like(ids, dtype=torch.bool),
                            torch.tensor([ids.shape[1]]),
                            torch.tensor([0]),
                            device,
                            "causal",
                        )
                        expected = adapter.forward_hidden(model, batch)
                        torch.testing.assert_close(
                            hidden, expected, atol=1e-5, rtol=1e-4
                        )

    def test_llama_cached_tails_preserve_each_position_with_eager_and_sdpa(self):
        import torch
        from types import SimpleNamespace
        from transformers import AutoModel
        from test_llama_extension import save_tiny_llama
        from puzuo.core.backbones import backbone_adapter
        from puzuo.core.joint import causal_chunk_states

        # Includes a chunk ending in the common prefix and one after the paired tails.
        sequences = [
            [4, 5, 6, 7, 8, 9],
            [4, 5, 6, 7, 10],
            [4, 5, 6, 7, 11, 12],
            [4, 5, 6, 7],
            [4, 5, 6, 7, 14],
        ]
        chunks = [{"q": SimpleNamespace(input_ids=ids)} for ids in sequences]
        adapter = backbone_adapter("llama")
        with TemporaryDirectory() as work, torch.inference_mode():
            save_tiny_llama(work)
            for backend in ("eager", "sdpa"):
                with self.subTest(backend=backend):
                    model = AutoModel.from_pretrained(
                        work, attn_implementation=backend
                    ).eval()
                    with patch.object(
                        adapter, "cached_forward", wraps=adapter.cached_forward
                    ) as forward:
                        outputs = list(
                            causal_chunk_states(
                                chunks, model, adapter, torch.device("cpu")
                            )
                        )
                    lengths = [call.args[1].shape[1] for call in forward.call_args_list]
                    self.assertEqual(
                        lengths, [6, 3, 1] if backend == "sdpa" else [6, 1, 2, 1]
                    )
                    self.assertEqual([chunk for chunk, _ in outputs], chunks)
                    for ids, (_, hidden) in zip(sequences, outputs, strict=True):
                        expected = model(
                            input_ids=torch.tensor([ids]), use_cache=False
                        ).last_hidden_state
                        torch.testing.assert_close(
                            hidden, expected, atol=1e-5, rtol=1e-4
                        )

    def test_joint_anchor_is_configured_in_the_recipe(self):
        from component_matrix import Case, make_fixture_models, write_recipe
        from puzuo.check import preview
        from puzuo.core.component_check import check_components

        with TemporaryDirectory() as work:
            root = Path(work)
            make_fixture_models(root)
            model = write_recipe(
                root,
                Case(
                    "project-joint",
                    "qwen3",
                    {"question_layout": "joint", "template": "my-joint"},
                ),
            )
            components = root / "components"
            path = components / "templates/joint/custom.jinja"
            from puzuo.core.catalog import BUNDLED_COMPONENTS
            from puzuo.core.component_manifest import init_components

            init_components(components, BUNDLED_COMPONENTS)
            path.write_text(
                "{# puzuo\nname: my-joint\nsyntax: jinja\n-#}{{ input.material }}"
                "{% for q in questions %}{{ q.text }}{{ q.anchor }}{% endfor %}"
            )
            self.assertTrue(check_components(components)["ok"])
            recipe = model / "model.yaml"
            settings = json.loads(recipe.read_text())
            for anchor, error in (
                (None, "requires score_anchor"),
                ("multi token", "must encode to one existing token"),
            ):
                with self.subTest(anchor=anchor):
                    settings["prompt"] = {"score_anchor": anchor}
                    recipe.write_text(json.dumps(settings))
                    checked = preview(model, scope="recipe")
                    self.assertEqual(checked["conflicts"][0]["code"], "template.anchor")
                    self.assertIn(error, checked["conflicts"][0]["message"])
            settings["prompt"] = {"score_anchor": "<|im_end|>"}
            recipe.write_text(json.dumps(settings))
            checked = preview(model, split="validation", line=1)
            self.assertTrue(checked["ok"], checked["conflicts"])
            for entry in checked["previews"].values():
                self.assertEqual(entry["anchor"]["text"], "<|im_end|>")
                self.assertNotIn("<|fim_suffix|>", entry["prompt"])

    def test_independent_anchor_renders_the_declared_final_token(self):
        from puzuo.core.templates import DecisionPrompt, recipe_prompt
        from puzuo.formats import NATIVE_TEMPLATE_FORMAT
        from test_inference import tiny_qwen_tokenizer

        tokenizer = tiny_qwen_tokenizer(["A", "B"])
        question = {"type": "choice", "criteria": {"a": "first", "b": "second"}}
        anchor = "{{ question.anchor }}"

        def render(body):
            template = DecisionPrompt(
                tokenizer,
                {
                    "readout": "question-last",
                    "types": ["choice"],
                    "labels": {"choice": ["A", "B"]},
                    "format_id": NATIVE_TEMPLATE_FORMAT,
                    "body": body,
                    "prompt": recipe_prompt(
                        body, "independent", {"score_anchor": "<|im_end|>"}
                    ),
                },
            )
            return template.render("Material", "action", question)

        literal = render("{{ question.text }}\n<|im_end|>")
        marked = render("{{ question.text }}\n" + anchor)
        self.assertEqual(marked.input_ids, literal.input_ids)
        self.assertEqual(marked.text, literal.text)
        for invalid in (
            anchor + "after",
            anchor * 2,
            "{% if false %}" + anchor + "{% endif %}<|im_end|>",
        ):
            with (
                self.subTest(body=invalid),
                self.assertRaisesRegex(ValueError, "exactly once at the end"),
            ):
                render(invalid)

    def test_joint_anchor_offsets_can_include_whitespace_consumed_by_tokenizer(self):
        from tokenizers import AddedToken

        from puzuo.core.joint import question_tokens
        from test_inference import tiny_qwen_tokenizer

        tokenizer = tiny_qwen_tokenizer(["A", "B"])
        anchor = "<|im_end|>"
        tokenizer.add_tokens(
            [AddedToken(anchor, lstrip=True, rstrip=True, special=True)],
            special_tokens=True,
        )
        anchor_id = tokenizer.convert_tokens_to_ids(anchor)
        text, ids, positions = question_tokens(
            tokenizer, "A \n[m:0]\n\nB\n[m:1]", "[m:", anchor, anchor_id, 2
        )
        encoding = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        self.assertEqual([ids[pos] for pos in positions], [anchor_id, anchor_id])
        start, end = encoding.offset_mapping[positions[0]]
        self.assertEqual(text[start:end], f" \n{anchor}\n\n")

    def test_custom_template_order_and_chunk_boundaries(self):
        from puzuo.core.templates import DecisionPrompt, recipe_prompt
        from puzuo.formats import NATIVE_TEMPLATE_FORMAT
        from test_inference import tiny_qwen_tokenizer

        tokenizer = tiny_qwen_tokenizer(["A", "B"])
        body = (
            "{{ input.material }}{% for q in questions|reverse %}{{ q.text }}"
            "{% for option in q.options %}{{ option.label }}: {{ option.text }}"
            "{% if not loop.last %}\n{% endif %}{% endfor %}{{ q.anchor }}{% endfor %}"
        )
        spec = {
            "question_layout": "joint",
            "readout": "question-anchor",
            "labels": {"choice": ["A", "B"]},
            "types": ["choice"],
            "format_id": NATIVE_TEMPLATE_FORMAT,
            "body": body,
            "prompt": recipe_prompt(
                body, "joint", {"score_anchor": "<|im_end|>", "chat_system": None}
            ),
        }
        questions = {
            f"q{i}": {
                "type": "choice",
                "instructions": f"question {i}",
                "criteria": {"a": "A", "b": "B"},
            }
            for i in range(4)
        }
        material = "full state containing <|im_end|>"
        template = DecisionPrompt(tokenizer, spec)
        (group,) = template.render_request(material, questions)
        self.assertEqual(list(group), list(questions))
        anchors = [p.question_position for p in group.values()]
        self.assertEqual(anchors, sorted(anchors, reverse=True))
        self.assertEqual(group["q0"].input_ids.count(tokenizer.eos_token_id), 4)
        limit = len(group["q0"].input_ids) - 1
        short = DecisionPrompt(tokenizer, {**spec, "max_prompt_tokens": limit})
        chunks = list(short.render_request(material, questions))
        self.assertEqual([list(c) for c in chunks], [["q0", "q1"], ["q2", "q3"]])
        for c in chunks:
            p = next(iter(c.values()))
            self.assertIn("full state containing", p.text)
            self.assertLessEqual(len(p.input_ids), limit)
        with self.assertRaisesRegex(ValueError, "complete material"):
            list(short.render_request(material * limit, questions))
        for invalid in (
            "{% if false %}{{ q.anchor }}{% endif %}",
            "{{ q.anchor }}" * 2,
        ):
            broken = DecisionPrompt(
                tokenizer,
                {**spec, "body": body.replace("{{ q.anchor }}", invalid)},
            )
            with self.assertRaisesRegex(ValueError, "exactly once"):
                list(broken.render_request(material, questions))

    def test_check_prints_each_joint_chunk_once(self):
        from component_matrix import Case, make_fixture_models, write_recipe
        from puzuo.check import preview

        with TemporaryDirectory() as work:
            root = Path(work)
            make_fixture_models(root)
            model = write_recipe(
                root,
                Case(
                    "joint",
                    "qwen35",
                    {
                        "question_layout": "joint",
                        "readout": "question-anchor",
                        "template": "joint",
                    },
                ),
            )
            recipe = model / "model.yaml"
            labels = {"true": "Manual review needed", "false": "No review needed"}
            questions = {
                f"q{i}": {"type": "noul", "instructions": "Review?", "criteria": labels}
                for i in range(4)
            }
            request = {
                "state": "This material occurs once per chunk.",
                "questions": questions,
            }
            sample = root / "request.json"
            sample.write_text(json.dumps(request))
            record = {**request, "targets": dict.fromkeys(questions, False)}
            (model / "train.jsonl").write_text(json.dumps(record) + "\n")

            def check(*args):
                output = StringIO()
                with redirect_stdout(output):
                    main(["check", str(model), *map(str, args)])
                return output.getvalue()

            report = preview(recipe, sample)
            self.assertTrue(report["ok"], report["conflicts"])
            first = report["previews"]["q0"]
            whole = check("--sample", sample)
            self.assertIn(f"Sample 1, chunk 1 ({first['tokens']} tokens)", whole)
            self.assertEqual(whole.count(first["prompt"]), 1)
            self.assertNotIn("Sample 1, chunk 2", whole)

            cfg = json.loads(recipe.read_text())
            cfg["data"]["max_prompt_tokens"] = first["tokens"] - 1
            recipe.write_text(json.dumps(cfg))
            # The two chunks render identical text, but are separate backbone inputs.
            for args in (
                ("--sample", sample),
                ("--split", "train", "--line", 1),
                ("--scope", "data"),
                ("--sample", model / "train.jsonl"),
            ):
                with self.subTest(args=args):
                    output = check(*args)
                    self.assertEqual(output.count(request["state"]), 2)
                    self.assertEqual(output.count("Sample 1, chunk "), 2)
                    before, after = output.split("Sample 1, chunk 2")
                    for i in range(4):
                        heading = f"Question q{i} (anchor at token "
                        self.assertEqual(output.count(heading), 1)
                        self.assertIn(heading, before if i < 2 else after)
                    self.assertEqual(output.count('A → false → "No review needed"'), 4)
                    self.assertEqual(
                        output.count('B → true → "Manual review needed"'), 4
                    )

    def test_joint_qwen35_training_evaluation_export_resume(self):
        from component_matrix import Case, make_fixture_models, write_recipe
        from puzuo.check import preview
        from puzuo.data.prepared import read_prepared
        from puzuo.inference import DecisionModel
        from puzuo.training.batching import collate_training
        from puzuo.core.backbones import backbone_adapter

        with (
            TemporaryDirectory() as work,
            patch.dict(os.environ, {"PUZUO_CACHE": "", "XDG_CACHE_HOME": work}),
        ):
            root = Path(work)
            make_fixture_models(root)
            model = write_recipe(root, Case("joint", "qwen35"))
            recipe = model / "model.yaml"
            cfg = json.loads(recipe.read_text())
            del cfg["template"], cfg["readout"]
            cfg.update(question_layout="joint")
            cfg["data"].update(calibration="calibration.jsonl", snapshot_prepared=True)
            cfg["training"].update(save_steps=1, epochs=2, batch_size=2)
            recipe.write_text(json.dumps(cfg))
            train_file = model / "train.jsonl"
            raw = json.loads(train_file.read_text())
            second = {
                **raw,
                "state": "second material",
                "questions": {"flag": raw["questions"]["flag"]},
                "targets": {"flag": False},
            }
            train_file.write_text(json.dumps(raw) + "\n" + json.dumps(second) + "\n")
            (model / "calibration.jsonl").write_text(
                json.dumps({**raw, "state": "calibration state"})
            )
            checked = preview(recipe)
            self.assertTrue(checked["ok"], checked["conflicts"])
            self.assertEqual(checked["resolved"]["attention"], "bidirectional")
            self.assertEqual(
                len({p["anchor"]["position"] for p in checked["previews"].values()}), 3
            )
            cfg["backbone"]["attention"] = "bidirectional"
            recipe.write_text(json.dumps(cfg))

            def cli(*args):
                output = StringIO()
                with redirect_stdout(output), redirect_stderr(StringIO()):
                    main([str(a) for a in args] + ["--device", "cpu"])
                return output.getvalue().strip()

            run = Path(cli("train", recipe))
            header, rows = read_prepared(run / "prepared/train.jsonl")
            self.assertEqual(header["attention"], "bidirectional")
            self.assertEqual(rows.joint_units, [[0, 1, 2], [3]])
            batch = collate_training(
                rows.__getitems__(range(4)), 0, header["head_rows"]
            )
            self.assertEqual(batch.question_count, 4)
            self.assertEqual(len(batch.main[0]), 2)
            self.assertEqual(batch.main[-1][:, 0].tolist(), [0, 0, 0, 1])
            predictions = root / "predictions.jsonl"
            cli("evaluate", run, "--predictions", predictions)
            cli("export", run)
            deployed = DecisionModel(run / "export", device="cpu")
            self.assertEqual(deployed.prompt.attention, "bidirectional")
            validation = json.loads((model / "validation.jsonl").read_text())
            from puzuo.core.catalog import using_components

            with using_components(deployed._component_code):
                adapter = backbone_adapter("qwen3_5_text")
            with patch.object(
                adapter, "forward_hidden", wraps=adapter.forward_hidden
            ) as forward:
                result = deployed.predict(validation)
            self.assertEqual(forward.call_count, 1)
            (prompts,) = deployed.prompt.render_request(
                validation["state"], validation["questions"]
            )
            self.assertEqual(
                result["usage"]["input_tokens"], len(prompts["flag"].input_ids)
            )
            self.assertEqual(list(result["answers"]), list(validation["questions"]))
            for line in predictions.read_text().splitlines():
                prediction = json.loads(line)
                answer = result["answers"][prediction["question_id"]]
                values = prediction["probabilities"]
                if prediction["type"] == "noul":
                    self.assertAlmostEqual(values["true"], answer["noul"], delta=0.01)
                else:
                    for key, value in values.items():
                        self.assertAlmostEqual(
                            value, answer["probabilities"][key], delta=0.01
                        )
            # Exercise token limits, readout positions, and calibrated scores through predict().
            question = next(
                q for q in validation["questions"].values() if q["type"] == "choice"
            )
            many = {
                "state": "shared material " * 8,
                "questions": {
                    str(i): {**question, "instructions": f"question {i}"}
                    for i in range(4)
                },
            }
            (whole,) = deployed.prompt.render_request(many["state"], many["questions"])
            with patch.object(
                deployed.prompt, "max_tokens", len(whole["0"].input_ids) - 1
            ):
                with patch.object(
                    adapter, "cached_forward", wraps=adapter.cached_forward
                ) as cached:
                    deployed.predict(many)
                    cached.assert_not_called()
                    with patch.object(deployed.prompt, "attention", "causal"):
                        actual = deployed.predict(many)
                        self.assertGreater(cached.call_count, 0)
                        with patch.object(
                            adapter, "supports_joint_prefix_cache", return_value=False
                        ):
                            baseline = deployed.predict(many)
                self.assertEqual(actual["usage"], baseline["usage"])
                self.assertEqual(list(actual["answers"]), list(many["questions"]))
                for key, answer in baseline["answers"].items():
                    for option, prob in answer["probabilities"].items():
                        self.assertAlmostEqual(
                            actual["answers"][key]["probabilities"][option],
                            prob,
                            delta=0.01,
                        )

            resumed = Path(cli("train", "--resume", run, "--max-steps", 2))
            self.assertTrue((resumed / "checkpoints/step-00000002").is_dir())

            cfg["training"].update(trainable="head", optimize_for="balanced")
            recipe.write_text(json.dumps(cfg))
            frozen = Path(cli("train", recipe))
            self.assertIn(
                "Frozen readout features: extracted",
                (frozen / "logs/train.log").read_text(),
            )
            reused = Path(cli("train", recipe))
            self.assertIn(
                "Frozen readout features: reused",
                (reused / "logs/train.log").read_text(),
            )
            cli("export", reused)
            self.assertEqual(
                set(
                    DecisionModel(reused / "export", device="cpu").predict(validation)[
                        "answers"
                    ]
                ),
                set(validation["questions"]),
            )
            from puzuo.core.catalog import BUNDLED_COMPONENTS

            from puzuo.core.component_manifest import init_components

            init_components(root / "components", BUNDLED_COMPONENTS)
            template = root / "components/templates/joint/joint.jinja"
            template.write_text(
                template.read_text()
                .replace("{{ question.anchor }}\n", "")
                .replace("Options:\n", "{{ question.anchor }}\nOptions:\n")
            )
            self.assertNotEqual(
                preview(recipe)["previews"]["flag"]["anchor"],
                checked["previews"]["flag"]["anchor"],
            )
            changed = Path(cli("train", recipe))
            summary = json.loads(
                (changed / "logs/metrics.jsonl").read_text().splitlines()[-1]
            )
            self.assertFalse(summary["feature_cache_hit"])
            self.assertFalse(summary["validation_feature_cache_hit"])
