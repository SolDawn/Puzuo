"""Exercise dashboard permissions, editing, live data and the job protocol offline."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
import yaml

from puzuo import api
from puzuo.dashboard.lan import lan_address
from puzuo.dashboard.server import create_app, main
from puzuo.dashboard.workspace import records, gpu_stats, devices, recent_events
from puzuo.dashboard.jobs import step_options
from puzuo.runs.storage import write_json


class DashboardLaunchTests(unittest.TestCase):
    @patch("socket.socket")
    def test_private_route_only(self, sock):
        probe = sock.return_value.__enter__.return_value
        for address in ("192.168.1.2", "10.0.0.2", "172.31.1.2"):
            probe.getsockname.return_value = (address, 0)
            self.assertEqual(lan_address(), address)
        for address in ("127.0.0.1", "0.0.0.0", "169.254.1.1", "203.0.113.2"):
            probe.getsockname.return_value = (address, 0)
            with self.assertRaisesRegex(ValueError, "--host"):
                lan_address()
        probe.connect.side_effect = OSError("offline")
        with self.assertRaisesRegex(ValueError, "--host"):
            lan_address()

    @patch.dict(os.environ, PUZUO_DASHBOARD_TOKEN="", PUZUO_DASHBOARD_VIEW_TOKEN="")
    @patch("puzuo.dashboard.lan.lan_address", return_value="192.168.1.2")
    @patch("socket.create_server")
    @patch("uvicorn.Server.run", autospec=True)
    def test_lan_launch(self, run, bind, address):
        bind.return_value.__enter__.return_value.getsockname.return_value = (
            address.return_value,
            9123,
        )
        output = StringIO()

        def verify(server, *, sockets):
            nonlocal secret
            self.assertEqual(len(sockets), 2)
            secret = Path(
                output.getvalue().split("Token file")[1].splitlines()[0].strip()
            )
            token = secret.read_text().strip()
            self.assertNotIn(token, output.getvalue())
            if os.name == "posix":
                self.assertFalse(secret.stat().st_mode & 0o077)
            for host in ("127.0.0.1", address.return_value):
                self.assertIn(f"http://{host}:9123", output.getvalue())
                with TestClient(
                    server.config.app, base_url=f"http://{host}:9123"
                ) as client:
                    self.assertEqual(client.get("/api/state").status_code, 401)
                    login = client.post(
                        "/api/login", headers={"x-puzuo": "1"}, json={"token": token}
                    )
                    self.assertEqual(login.json(), {"role": "view"})

        secret = None
        run.side_effect = verify
        with redirect_stdout(output):
            main(["--lan", "--read-only", "--port", "0"])
        self.assertFalse(secret.exists())
        self.assertEqual(
            [call.args[0] for call in bind.call_args_list],
            [(address.return_value, 0), ("127.0.0.1", 9123)],
        )

    @patch.dict(os.environ, PUZUO_DASHBOARD_TOKEN="", PUZUO_DASHBOARD_VIEW_TOKEN="")
    @patch("puzuo.dashboard.lan.lan_address", return_value="192.168.1.2")
    @patch("socket.create_server")
    @patch("uvicorn.Server.run", autospec=True)
    def test_terminal_token(self, run, bind, address):
        output = StringIO()
        with (
            redirect_stdout(output),
            patch.object(output, "isatty", return_value=True),
            patch.dict(os.environ, NO_COLOR="1"),
        ):
            main(["--lan"])
        token = output.getvalue().split("Token ")[-1].split()[0]
        self.assertEqual(output.getvalue().count(token), 1)
        app = run.call_args.args[0].config.app
        with TestClient(app) as client:
            login = client.post(
                "/api/login", headers={"x-puzuo": "1"}, json={"token": token}
            )
            self.assertEqual(login.json(), {"role": "edit"})

    @patch.dict(
        os.environ,
        PUZUO_DASHBOARD_TOKEN="configured-secret",
        PUZUO_DASHBOARD_VIEW_TOKEN="",
    )
    @patch("puzuo.dashboard.lan.lan_address", return_value="192.168.1.2")
    @patch("socket.create_server")
    @patch("uvicorn.Server.run", autospec=True)
    def test_configured_token_is_private(self, run, bind, address):
        output = StringIO()
        with redirect_stdout(output):
            main(["--lan"])
        self.assertNotIn("configured-secret", output.getvalue())
        self.assertIn("PUZUO_DASHBOARD_TOKEN", output.getvalue())
        app = run.call_args.args[0].config.app
        with TestClient(app) as client:
            login = client.post(
                "/api/login",
                headers={"x-puzuo": "1"},
                json={"token": "configured-secret"},
            )
            self.assertEqual(login.json(), {"role": "edit"})

    @patch.dict(os.environ, PUZUO_DASHBOARD_TOKEN="", PUZUO_DASHBOARD_VIEW_TOKEN="")
    def test_invalid_bind_options(self):
        for args in (
            ["--lan", "--host", "127.0.0.1"],
            ["--host", "0.0.0.0"],
            ["--lan", "--port", "65536"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(args)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.headers = {"x-puzuo": "1"}
        self.base = "http://127.0.0.1"
        self.app = create_app(self.root)
        self.client = TestClient(self.app, base_url=self.base, headers=self.headers)
        self.recipe = {
            "path": "recipes/demo/model.yaml",
            "source": "name: demo\nbackbone:\n  path: ../../weights/local\ndata:\n  train: ../../data/demo.jsonl\n",
        }
        mock = patch("puzuo.dashboard.workspace.gpu_stats", return_value=[])
        mock.start()
        self.addCleanup(mock.stop)

    def test_geometry_uses_unsaved_source(self):
        from test_inference import save_tiny_qwen3

        save_tiny_qwen3(self.root / "weights/local")
        data = self.root / "data/demo.jsonl"
        data.parent.mkdir()
        data.write_bytes(
            (
                Path(__file__).resolve().parents[1] / "data/example/train.jsonl"
            ).read_bytes()
        )
        path = self.root / self.recipe["path"]
        path.parent.mkdir(parents=True)
        path.write_text(self.recipe["source"])
        draft = self.recipe["source"] + "projector: [{name: linear, output_size: 17}]\n"
        reply = self.client.post("/api/geometry", json={**self.recipe, "source": draft})
        self.assertEqual(reply.status_code, 200, reply.text[:500])
        stages = reply.json()["architecture"]["stages"]
        self.assertEqual(stages["projector.0"]["parameters"], 33 * 17)
        self.assertEqual(stages["head"]["input"], 17)
        self.assertEqual(path.read_text(), self.recipe["source"])

    def test_draft_checks_are_read_only_even_before_first_save(self):
        from test_inference import save_tiny_qwen3

        path = self.root / self.recipe["path"]
        save_tiny_qwen3(self.root / "weights/local")
        data = self.root / "data/demo.jsonl"
        data.parent.mkdir()
        data.write_bytes(
            (
                Path(__file__).resolve().parents[1] / "data/example/train.jsonl"
            ).read_bytes()
        )

        def preview(source, scope):
            reply = self.client.post(
                "/api/preview", json={**self.recipe, "source": source, "scope": scope}
            )
            self.assertEqual(reply.status_code, 200, reply.text[:500])
            return reply.json()

        source = self.recipe["source"]
        for scope in ("recipe", "train"):
            result = preview(source, scope)
            self.assertTrue(result["ok"], result["conflicts"])
            self.assertEqual(result["coverage"]["model_shapes"], scope == "train")
            self.assertTrue(result["execution"]["parts"])
            self.assertFalse(path.parent.exists())
        for field, layer, expected, actual in (
            ("input_size", "name: linear, options: {input_size: 8}", 8, 16),
            ("share", "share: 0", 32, 16),
            ("add", "name: linear, output_size: 8, add: input", 32, 8),
            ("when", "name: linear, output_size: 8, when: [choice]", 16, 8),
        ):
            with self.subTest(field=field):
                draft = (
                    source
                    + "types: [choice]\nheads: {choice: linear}\nprojector:\n  - {name: linear, output_size: 16}\n  - {"
                    + layer
                    + "}\n"
                )
                static = self.client.post(
                    "/api/draft", json={**self.recipe, "source": draft}
                ).json()["matches"]["diagnostics"][0]
                issue = preview(draft, "train")["conflicts"][0]
                self.assertEqual(static, issue)
                self.assertEqual(issue["code"], "projector." + field)
                self.assertEqual(
                    issue["lines"]["projector.1." + field], len(draft.splitlines())
                )
                self.assertEqual(
                    (issue["expected"], issue["actual"]), (expected, actual)
                )
        self.assertFalse(path.parent.exists())
        path.parent.mkdir(parents=True)
        path.write_text("# keep formatting\n" + source)
        before = path.stat().st_mtime_ns
        draft = source + "types: [choice]\nreadout: candidate-last\nhead: mlp\n"
        for scope in ("recipe", "train"):
            failed = preview(draft, scope)
            self.assertFalse(failed["ok"])
            self.assertEqual(failed["conflicts"][0]["code"], "head.candidate_scores")
            self.assertEqual(
                failed["conflicts"][0]["lines"]["head"], len(draft.splitlines())
            )
            self.assertNotIn("alternatives", failed)
            self.assertEqual(path.read_text(), "# keep formatting\n" + source)
            self.assertEqual(path.stat().st_mtime_ns, before)
        self.assertEqual(
            self.client.post(
                "/api/preview", json={**self.recipe, "path": "../bad.yaml"}
            ).status_code,
            400,
        )

    def test_network_draft_static_shapes_and_errors(self):
        weights = self.root / "weights/local"
        weights.mkdir(parents=True)
        (weights / "config.json").write_text('{"model_type":"qwen3","hidden_size":32}')
        original = (
            self.recipe["source"]
            + """network:
  inputs:
    - {id: left, source: state}
    - {id: right, source: question}
  nodes:
    - {id: result, from: [left, right], block: cross-attention}
  output: result
"""
        )

        def preview(source):
            response = self.client.post(
                "/api/draft", json={**self.recipe, "source": source}
            )
            self.assertEqual(response.status_code, 200, response.text[:160])
            self.assertEqual(response.json()["source"], source)
            return response.json()["matches"]

        good = preview(original)
        self.assertTrue(good["ok"], good["conflicts"])
        self.assertEqual(good["network_widths"]["result"], 32)
        self.assertIn("candidate-last", good["unavailable"]["readouts"])
        bad = preview(original.replace("cross-attention", "concat"))
        self.assertFalse(bad["ok"])
        self.assertEqual(
            bad["diagnostics"][0]["lines"]["network.nodes.0.from"],
            len(original.splitlines()) - 1,
        )
        self.assertFalse(preview(original.replace("left, right", "left, result"))["ok"])
        self.assertFalse((self.root / self.recipe["path"]).exists())

    def test_canvas_routes_and_layer_validation(self):
        def draft(changes, source=None):
            response = self.client.post(
                "/api/draft",
                json={
                    **self.recipe,
                    "source": source or self.recipe["source"],
                    "changes": changes,
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()

        weights = self.root / "weights/local"
        weights.mkdir(parents=True)
        (weights / "config.json").write_text(
            '{"model_type":"qwen3","num_hidden_layers":4,"hidden_size":32}'
        )
        good = draft(
            {
                "types": ["choice", "score"],
                "heads": {"choice": "mlp", "score": "ordinal"},
                "features": {"layers": [-1, 0], "fusion": "weighted-sum"},
                "projector": ["rmsnorm", {"name": "linear", "output_size": 16}],
                "task_losses": {"choice": "focal"},
            }
        )
        self.assertTrue(good["matches"]["ok"], good["matches"]["conflicts"])
        invalid = draft(
            {"heads": {"choice": "ordinal", "score": "ordinal"}}, good["source"]
        )
        diagnostic = invalid["matches"]["diagnostics"][0]
        self.assertEqual(diagnostic["task"], "choice")
        self.assertIn("heads.choice", diagnostic["fields"])
        self.assertNotIn("heads.score", diagnostic["fields"])
        mismatch = draft(
            {
                "projector": [
                    {"name": "linear", "output_size": 16},
                    {
                        "name": "linear",
                        "from": "input",
                        "add": 0,
                        "input_size": 16,
                        "output_size": 16,
                    },
                ]
            },
            good["source"],
        )
        width = mismatch["matches"]["diagnostics"][0]
        self.assertIn("projector.1.input_size", width["lines"])
        self.assertEqual(
            (width["code"], width["actual"], width["expected"]),
            ("projector.input_size", 32, 16),
        )
        self.assertNotIn("ordinal", good["matches"]["routes"]["choice"])
        self.assertIn("ordinal", good["matches"]["routes"]["score"])
        blocked = good["matches"]["route_unavailable"]
        self.assertIn("task.score_only", blocked["choice"]["heads"]["ordinal"])
        self.assertNotIn("ordinal", blocked["score"]["heads"])
        self.assertIn("multilabel", blocked["choice"]["losses"]["dice"])
        for change, field in [
            ({"features": {"layers": [-1, 3]}}, "features.layers"),
            ({"projector": [{"name": "linear", "output_size": 0}]}, "projector.0"),
            ({"heads": {"choice": "ordinal", "score": "linear"}}, "choice"),
            ({"task_losses": {"choice": "dice"}}, "choice"),
            ({"heads": {"score": "linear"}}, "heads"),
        ]:
            with self.subTest(change=change):
                result = draft(change, good["source"])["matches"]
                self.assertFalse(result["ok"])
                self.assertIn(field, str(result["conflicts"]))
        shared = draft(
            {"heads": None, "head": "linear", "task_losses": None, "projector": None},
            good["source"],
        )
        self.assertTrue(shared["matches"]["ok"])
        self.assertFalse({"heads", "task_losses", "projector"} & shared["raw"].keys())

    def test_remove_optional_parts_and_restore_defaults(self):
        source = self.recipe["source"] + (
            "tuner: frozen\nloss: focal\ncallbacks: [progress]\n"
            "features: {layers: [-1, -2], fusion: weighted-sum}\n"
            "export: {quantization: int8}\n"
        )
        remove = {
            "tuner": None,
            "loss": None,
            "callbacks": None,
            "features": {"fusion": None},
            "export": {"quantization": None},
        }
        result = self.client.post(
            "/api/draft", json={**self.recipe, "source": source, "changes": remove}
        )
        self.assertEqual(result.status_code, 200, result.text)
        expected = yaml.safe_load(self.recipe["source"])
        expected["features"] = {"layers": [-1, -2]}
        self.assertEqual(yaml.safe_load(result.json()["source"]), expected)
        self.assertEqual(result.json()["raw"], expected)

    def test_canvas_offers_packs_but_requires_an_explicit_source(self):
        from puzuo.dashboard.assembly import assembly_matches
        from puzuo.dashboard.workspace import Workspace, selected_components

        catalog = Workspace(self.root).catalog()
        head = next(r for r in catalog if r["group"] == "heads" and r["name"] == "mlp")
        catalog.append(
            {**head, "source": "lab", "pack": {"version": "2.0"}, "name": "lab-mlp"}
        )

        def matches(raw):
            return assembly_matches(catalog, selected_components(raw), raw)

        self.assertIn("lab-mlp", matches({})["routes"]["choice"])
        raw = {"types": ["choice"], "heads": {"choice": "lab-mlp"}}
        self.assertFalse(matches(raw)["ok"])
        raw["sources"] = {"heads/lab-mlp": "lab==2.0"}
        self.assertTrue(matches(raw)["ok"])
        raw["sources"]["heads/lab-mlp"] = "lab==1.0"
        with self.assertRaisesRegex(ValueError, "installed 2.0"):
            matches(raw)

    def test_access(self):
        for args in (
            {"remote": True},
            {"viewer": "viewer"},
            {"token": "x", "viewer": "x"},
        ):
            with self.assertRaises(ValueError):
                create_app(self.root, **args)
        app = create_app(self.root, token="operator", viewer="reader", remote=True)
        with TestClient(app, base_url="https://example.org") as client:
            self.assertEqual(client.get("/api/state").status_code, 401)
            self.assertEqual(client.post("/api/login", json={}).status_code, 403)
            client.headers.update(self.headers)
            self.assertEqual(
                client.post("/api/login", json={"token": "wrong"}).status_code, 401
            )
            self.assertEqual(
                client.post("/api/login", json={"token": "reader"}).json()["role"],
                "view",
            )
            self.assertEqual(client.get("/api/state").json()["role"], "view")
            self.assertTrue(
                client.post("/api/draft", json=self.recipe).json()["matches"]["ok"]
            )
            for path in ("save", "tag", "jobs", "jobs/1/stop", "geometry"):
                self.assertEqual(
                    client.post("/api/" + path, json=self.recipe).status_code, 403
                )
            self.assertTrue(client.post("/api/logout").json()["ok"])
            self.assertEqual(client.get("/api/state").status_code, 401)
            self.assertEqual(
                client.get(
                    "/api/state", headers={"Authorization": "Bearer operator"}
                ).json()["role"],
                "edit",
            )
        self.assertEqual(
            self.client.get(
                "/api/state", headers={"origin": "http://bad.test"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/api/state", headers={"host": "bad.test"}).status_code, 403
        )
        with TestClient(
            create_app(self.root, read_only=True),
            base_url=self.base,
            headers=self.headers,
        ) as client:
            self.assertEqual(client.post("/api/jobs", json={}).status_code, 403)
            self.assertEqual(
                client.post("/api/preview", json=self.recipe).status_code, 403
            )

    def test_upstream_choices_preserve_downstream_conflicts(self):
        def draft(changes):
            return self.client.post(
                "/api/draft", json={**self.recipe, "changes": changes}
            ).json()

        before = draft({"types": ["choice"], "head": "mlp"})
        self.assertIn("candidate-last", before["matches"]["choices"]["readouts"])
        after = draft({"types": ["choice"], "head": "mlp", "readout": "candidate-last"})
        self.assertEqual(after["raw"]["head"], "mlp")
        self.assertFalse(after["matches"]["ok"])
        self.assertIn(
            "one vector per question", after["matches"]["unavailable"]["heads"]["mlp"]
        )
        self.assertEqual(
            set(after["matches"]["diagnostics"][0]["lines"]), {"readout", "head"}
        )
        self.assertIn("candidate-mlp", after["matches"]["choices"]["heads"])
        self.assertIn("standard", after["matches"]["choices"]["labels"])
        self.assertIn("nll", after["matches"]["choices"]["losses"])
        self.assertEqual(
            after["matches"]["diagnostics"][0]["fields"], ["head", "readout"]
        )
        self.assertEqual(
            after["matches"]["diagnostics"][0]["code"], "head.candidate_scores"
        )
        self.assertNotIn("attention", after["raw"]["backbone"])

    def test_draft_save_and_conflicts(self):
        self.assertIn("app.js", self.client.get("/").text)
        self.assertIn("Content-Security-Policy", self.client.get("/app.js").headers)
        self.assertTrue(self.client.get("/api/components").json())
        self.assertTrue(
            self.client.post("/api/discover", json={"heads": "mlp"}).json()["ok"]
        )
        self.assertTrue(api.compatible({"heads": "mlp"}, project=self.root)["ok"])
        draft = self.client.post("/api/draft", json=self.recipe).json()
        self.assertIn("mlp", draft["matches"]["choices"]["heads"])
        self.assertNotIn("candidate-last", draft["matches"]["choices"]["readouts"])
        updated = self.client.post(
            "/api/draft",
            json={
                **self.recipe,
                "changes": {"readout": "candidate-last", "types": ["score"]},
            },
        ).json()
        self.assertFalse(updated["matches"]["ok"])
        self.assertIn("candidate-last", updated["source"])
        saved = self.client.post("/api/save", json=self.recipe).json()
        self.assertEqual(
            self.client.get(
                "/api/document", params={"path": self.recipe["path"]}
            ).json(),
            saved,
        )
        self.assertEqual(
            self.client.post("/api/save", json=self.recipe).status_code, 400
        )
        changed = {
            **self.recipe,
            "source": "head: mlp\n",
            "revision": saved["revision"],
        }
        self.assertNotEqual(
            self.client.post("/api/save", json=changed).json()["revision"],
            saved["revision"],
        )
        self.assertEqual(self.client.post("/api/save", json=changed).status_code, 400)
        self.assertEqual(
            self.client.get("/api/state").json()["recipes"], [self.recipe["path"]]
        )
        spec = {
            "path": "experiments/grid.yaml",
            "source": "experiment:\n  base: ../recipes/demo/model.yaml\n  combinations: {head: [linear]}\n",
        }
        self.assertEqual(self.client.post("/api/save", json=spec).status_code, 200)
        self.assertIn(
            "--dry-run",
            self.app.state.jobs.operation(
                {"action": "preview", "path": spec["path"]}, None
            ),
        )

    def test_path_confinement_and_archives(self):
        for path in ("../outside.yaml", "outputs/x.yaml", "recipes/bad.txt"):
            self.assertEqual(
                self.client.post(
                    "/api/save", json={**self.recipe, "path": path}
                ).status_code,
                400,
            )
        for source in (
            "data: {train: ../../../bad}",
            "output: ../../weights",
            "backbone: broken",
        ):
            self.assertEqual(
                self.client.post(
                    "/api/draft", json={**self.recipe, "source": source}
                ).status_code,
                400,
            )
        directory = self.root / "outputs/demo/v1/export"
        write_json(directory / "decision_config.json", {"model": "test"})

        def download():
            return self.client.get("/api/download", params={"path": str(directory)})

        with ZipFile(BytesIO(download().content)) as archive:
            self.assertEqual(archive.namelist(), ["decision_config.json"])
        (directory / "unsafe").symlink_to(self.root / "data")
        self.assertEqual(download().status_code, 400)
        self.assertEqual(
            self.client.get("/api/download", params={"path": "outputs"}).status_code,
            400,
        )
        for payload in (
            {"action": "infer"},
            {"action": "infer", "models": ["../x"], "requests": [{}]},
            {"action": "other", "path": "x"},
            {"action": "resume", "path": "outputs/no-run"},
        ):
            self.assertEqual(
                self.client.post("/api/jobs", json=payload).status_code, 400
            )
        with self.assertRaises(ValueError):
            list(step_options({"max_steps": True}))

    def test_detached_job_cannot_signal_an_unrelated_process(self):
        from puzuo.dashboard.jobs import worker_alive

        key = "a" * 32
        info = dict(id=key, start="1", pid=123)
        with (
            patch("puzuo.dashboard.jobs.alive", return_value=True),
            patch("pathlib.Path.read_bytes", return_value=b"OTHER=x") as read,
        ):
            self.assertFalse(worker_alive(info, key))
            read.return_value = ("PUZUO_JOB_ID=" + key + "\0").encode()
            self.assertTrue(worker_alive(info, key))
            self.assertFalse(worker_alive(info, "b" * 32))

    def test_export_options_distinguish_recipe_defaults_from_explicit_false(self):
        from puzuo.dashboard.jobs import export_args

        run = self.root / "outputs/demo/v1"
        run.mkdir(parents=True)
        (run / "run.yaml").write_text("{}")
        workspace = self.app.state.jobs.workspace
        value = "outputs/demo/v1"
        payload = {"path": value}
        args = export_args(workspace, payload, self.root, value)
        self.assertEqual(args, ["puzuo", "export", str(run)])
        payload.update(verify=False, bundle=True)
        args = export_args(workspace, payload, self.root, value)
        self.assertEqual(args[-2:], ["--no-verify", "--bundle"])
        payload.update(verify="false")
        with self.assertRaisesRegex(ValueError, "verify must be boolean"):
            export_args(workspace, payload, self.root, value)

    def test_jobs_and_cancellation(self):
        self.client.post("/api/save", json=self.recipe)
        self.assertEqual(self.client.get("/api/jobs/abc").status_code, 400)
        with patch("puzuo.dashboard.jobs.subprocess.Popen") as popen:
            process = popen.return_value
            process.pid = 123
            process.poll.return_value = None
            done = threading.Event()
            process.wait.side_effect = lambda: 0 if done.wait(4) else 1
            reply = self.client.post(
                "/api/jobs",
                json={
                    "path": self.recipe["path"],
                    "action": "train",
                    "max_steps": 3,
                    "device": "cpu",
                },
            ).json()
            key = reply["id"]
            self.assertIn("--max-steps", popen.call_args.args[0])
            self.assertNotIn("PUZUO_DASHBOARD_TOKEN", popen.call_args.kwargs["env"])
            path = self.root / ".puzuo/jobs" / key
            self.assertEqual(self.client.get("/api/state").json()["jobs"][0]["id"], key)
            self.assertEqual(
                self.client.post("/api/jobs/" + key + "/stop").json()["status"],
                "stopping",
            )
            self.assertTrue((path / "pause").is_file())
            (path / "stdout").write_text("outputs/demo/v1")
            write_json(
                self.root / "outputs/demo/v1/logs/events.jsonl", {"event": "run_paused"}
            )
            done.set()
            for _ in range(100):
                if key not in self.app.state.jobs.active:
                    break
                time.sleep(0.01)
            job = self.client.get("/api/jobs/" + key).json()
            self.assertEqual(job["status"], "paused")
            self.assertEqual(job["result"], "outputs/demo/v1")
            self.assertEqual(
                self.client.post("/api/jobs/" + key + "/stop").status_code, 400
            )

    def test_history_tracks_appends_and_rare_validation(self):
        path = self.root / "metrics.jsonl"
        rows = [
            {"step": i, "event": "validation" if i == 7 else "train"}
            for i in range(101)
        ]
        path.write_text(
            "".join(json.dumps(x) + "\n" for x in rows) + '{"event":"train"'
        )
        data = records(path, 8)
        self.assertLessEqual(len(data), 18)
        self.assertEqual((data[0], data[-1]), (rows[0], rows[-1]))
        self.assertIn(rows[7], data)
        with path.open("a") as file:
            file.write(',"step":101}\n')
        self.assertEqual(records(path, 8)[-1]["step"], 101)
        self.assertEqual(recent_events(path)[-1]["step"], 101)
        with (
            patch("puzuo.dashboard.workspace.which", return_value="nvidia-smi"),
            patch("subprocess.check_output", return_value="0, GPU, 60, 100, 400, 72\n"),
        ):
            gpus = gpu_stats()
        self.assertEqual(gpus[0]["memory.used"], 100)
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "3,6"}):
            self.assertEqual(devices(gpus), ["cuda:0", "cuda:1"])

    def test_schemas(self):
        from importlib.resources import files

        root = Path(__file__).resolve().parents[1]
        for name, source in (
            ("model", "recipes/example/model.yaml"),
            ("model", "recipes/dual-tower/model.yaml"),
            ("model", "recipes/hybrid/model.yaml"),
            ("model", "recipes/cross-model/model.yaml"),
            ("model", "recipes/siamese-retrieval/model.yaml"),
            ("model", "recipes/cross-encoder/model.yaml"),
            ("model", "recipes/textcnn/model.yaml"),
            ("model", "recipes/gqa-encoder/model.yaml"),
            ("model", "recipes/gated-fusion/model.yaml"),
            ("model", "recipes/vision-language/model.yaml"),
            ("model", "recipes/image-retrieval/model.yaml"),
            ("model", "recipes/vision-fusion/model.yaml"),
            ("experiment", "experiments/example/experiment.yaml"),
        ):
            schema = json.loads(
                files("puzuo.schemas").joinpath(name + ".schema.json").read_text()
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(
                yaml.safe_load((root / source).read_text())
            )
