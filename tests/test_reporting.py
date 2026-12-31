"""Training telemetry and rendering without model weights."""

from contextlib import redirect_stdout
from io import StringIO
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

from puzuo.cli.terminal import (
    cell_width,
    cli_diagnostics,
    heading,
    keep_load_warning,
    memory,
    table,
)
from puzuo.runs.inspect import last_event
from puzuo.runs.library import status as run_status
from puzuo.training.reporting import TrainingReporter
from puzuo.training.terminal import progress_lines
from puzuo.training.session import TrainingProgress


class ReportingTests(unittest.TestCase):
    def test_cli_only_filters_known_torchao_notices_and_restores_settings(self):
        logger = logging.getLogger("torch.utils._pytree")
        filters = list(logger.filters)
        enum = type(
            "KernelPreference",
            (),
            {"__module__": "torchao.quantization.quantize_.common.kernel_preference"},
        )
        message = "%s register_constant() on Enum subclasses is deprecated"
        example = r"invalid escape sequence '\.'"
        source = "/env/torchao/quantization/quant_api.py"
        with (
            warnings.catch_warnings(record=True) as emitted,
            patch("sys.warnoptions", []),
        ):
            warnings.simplefilter("always")
            with self.assertLogs(logger, level="WARNING") as records:
                with self.assertRaisesRegex(ValueError, "stop"), cli_diagnostics():
                    logger.warning(message, enum)
                    logger.warning(message, str)
                    logger.error(message, enum)
                    logger.warning("Unexpected kernel %s", enum)
                    warnings.warn_explicit(example, SyntaxWarning, source, 1)
                    warnings.warn_explicit(example, SyntaxWarning, "/custom.py", 1)
                    warnings.warn_explicit("New syntax issue", SyntaxWarning, source, 2)
                    raise ValueError("stop")
                logger.warning(message, enum)
                warnings.warn_explicit(example, SyntaxWarning, source, 1)
            self.assertEqual(
                [w.filename for w in emitted], ["/custom.py", source, source]
            )
        self.assertEqual([r.args[0] for r in records.records], [str, enum, enum, enum])
        self.assertEqual(logger.filters, filters)

    def test_run_status_does_not_assume_an_unfinished_run_is_active(self):
        self.assertEqual(run_status(None, {}), "Unfinished")
        with TemporaryDirectory() as root:
            path = Path(root) / "events.jsonl"
            for event, status in [
                ("train", "Unfinished"),
                ("run_interrupted", "Interrupted"),
                ("run_failed", "Failed"),
                ("run_paused", "Paused"),
                ("run_completed", "Completed"),
            ]:
                with self.subTest(event=event):
                    path.write_text(json.dumps({"event": event}) + '\n{"event":')
                    self.assertEqual(run_status(last_event(path), {}), status)

    def test_color_and_table_width(self):
        output = StringIO()
        output.isatty = lambda: True
        with (
            redirect_stdout(output),
            patch.dict(os.environ, TERM="xterm", COLUMNS="80"),
        ):
            os.environ.pop("NO_COLOR", None)
            self.assertIn("\x1b", heading("Check"))
            os.environ["NO_COLOR"] = "1"
            self.assertEqual(heading("Check"), "Puzuo  /  Check")
            table(["Task", "Count"], [("判断", 1), ("score", 2)], numeric=["Count"])
            header, first, second = output.getvalue().splitlines()
            self.assertEqual(cell_width(first), cell_width(second))
            self.assertEqual(cell_width(header), cell_width(second))
            os.environ["COLUMNS"] = "20"
            table(["Run", "Status"], [("a long run name/v1", "Failed")])
            self.assertIn("a long run name/v1\n  Status", output.getvalue())

    def test_loading_warnings_are_preserved_except_the_unused_language_head(self):
        def keep(rows):
            message = f"Model LOAD REPORT from: base\nKey | Status\n----+----\n{rows}\n\nNotes:\n"
            return keep_load_warning(SimpleNamespace(getMessage=lambda: message))

        unused = "lm_head.weight | UNEXPECTED |  |"
        self.assertFalse(keep(unused))
        self.assertTrue(keep(unused + "\nprojection | MISSING |  |"))
        self.assertTrue(keep("lm_head.weight | MISSING |  |"))

    def test_loss_window_includes_unlogged_steps_and_resets_on_resume(self):
        metrics, events = StringIO(), StringIO()
        reporter = TrainingReporter(
            StringIO(),
            StringIO(),
            metrics,
            events,
            run_id="demo",
            interval=100,
        )
        progress = TrainingProgress(steps=7, examples_seen=42, forward_tokens=99)
        with (
            redirect_stdout(StringIO()),
            patch("puzuo.training.reporting.training_lines", return_value=[]),
        ):
            reporter.start(progress, 28, SimpleNamespace(type="cpu"))
        for loss in range(1, 22):
            progress.steps += 1
            progress.examples_seen += 2
            progress.forward_tokens += 3
            reporter.step(progress, 1, float(loss), {"head": 0.001}, 0.5)
        start, first, last = map(json.loads, events.getvalue().splitlines())
        self.assertEqual(start["step"], 7)
        self.assertEqual(first["step"], 8)
        self.assertEqual(last["loss_mean"], 11.5)
        self.assertEqual(last["step"], 28)
        self.assertEqual(last["eta_seconds"], 0)
        self.assertEqual(
            [first, last], list(map(json.loads, metrics.getvalue().splitlines()))
        )

    def test_repeated_spikes_keep_all_events(self):
        events, output = StringIO(), StringIO()
        reporter = TrainingReporter(
            StringIO(), StringIO(), StringIO(), events, run_id="demo", interval=100
        )
        progress = TrainingProgress()
        with (
            redirect_stdout(output),
            patch("puzuo.training.reporting.training_lines", return_value=[]),
            patch(
                "puzuo.runs.health.monitor",
                return_value=[("loss_spike", "spike detected")],
            ),
        ):
            reporter.start(progress, 51, SimpleNamespace(type="cpu"))
            for step in range(1, 52):
                progress.steps = step
                reporter.step(progress, 1, 2.3, {}, 0.5)
        self.assertEqual(output.getvalue().count("spike detected"), 2)
        self.assertEqual(reporter.warning_counts["loss_spike"], 51)
        self.assertEqual(
            sum(
                json.loads(line)["event"] == "warning"
                for line in events.getvalue().splitlines()
            ),
            51,
        )

    def test_progress_keeps_whole_fields_on_narrow_terminals(self):
        row = dict(
            step=1000,
            total_steps=1001,
            epoch=2,
            eta_seconds=90,
            loss=0.123,
            loss_mean=0.11,
            grad_norm=1.1,
            allocated_bytes=2**30,
            questions_per_second=3.2,
            tokens_per_second=1024,
            learning_rates={"head": 0.001},
        )
        for width in (16, 40, 80, 120):
            top, bottom = progress_lines(row, width)
            self.assertLessEqual(max(len(top), len(bottom)), width)
            self.assertIn("99%", top)
            self.assertIn("Loss 0.12300", bottom)
            if width >= 40:
                self.assertIn("ETA 00:01:30", top)
            if width >= 80:
                self.assertIn("1.00 GiB", bottom)
                self.assertIn("head_lr=1e-3", bottom)
        row["learning_rates"] = {"head": 0.0001, "lora": 0.0000234567}
        _, bottom = progress_lines(row, 120)
        self.assertIn("head_lr=1e-4  lora_lr=2.35e-5", bottom)
        self.assertIn("grad 1.1", bottom)
        self.assertEqual(row["learning_rates"]["lora"], 0.0000234567)
        self.assertEqual(memory(2**20), "1.0 MiB")
