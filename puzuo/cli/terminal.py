"""Presentation shared by the CLI. Keep inspection commands independent of torch."""

from contextlib import contextmanager
from logging import WARNING, getLogger
import os
from pathlib import Path
import re
from shutil import get_terminal_size
import sys
from unicodedata import combining, east_asian_width
import warnings


def unstyled(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def styled(text, code, stream=None):
    if stream is None:
        stream = sys.stdout
    terminal = getattr(stream, "terminal", stream)
    if "NO_COLOR" in os.environ or os.getenv("TERM") == "dumb" or not terminal.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def heading(command, detail=None):
    title = styled("Puzuo", "1;36") + "  /  " + styled(command, "1")
    return title if detail is None else f"{title}  /  {detail}"


def section(title):
    return "\n" + styled(title, "1;36")


def fields(label, *values):
    return f"  {label:<13} " + "  |  ".join(str(v) for v in values if v is not None)


def location(path):
    path = Path(path)
    return str(
        path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
    )


def memory(size):
    if size < 1024:
        return f"{size:,} B"
    if size < 2**20:
        return f"{size / 1024:.1f} KiB"
    if size < 2**30:
        return f"{size / 2**20:.1f} MiB"
    return f"{size / 2**30:.2f} GiB"


def quantity(value, unit):
    return f"{value:,} {unit}" + ("" if value == 1 else "s")


def cell_width(text):
    return sum(
        2 if east_asian_width(c) in "FW" else 1 for c in text if not combining(c)
    )


def table(headers, rows, *, numeric=()):
    """Align by display cells. Keep long identifiers intact on narrow terminals."""
    rows = [[str(v) if v is not None else "-" for v in row] for row in rows]
    widths = [max(map(cell_width, column)) for column in zip(headers, *rows)]
    if sum(widths) + 2 * len(headers) > get_terminal_size().columns:
        for index, row in enumerate(rows):
            if index:
                print()
            for key, value in zip(headers, row):
                print(fields(key, value))
        return

    def line(row):
        cells = []
        for key, value, width in zip(headers, row, widths):
            pad = " " * (width - cell_width(value))
            cells.append(pad + value if key in numeric else value + pad)
        return "  " + "  ".join(cells).rstrip()

    print(styled(line(headers), "1"))
    for row in rows:
        print(line(row))


def metric_table(metrics, temperatures=None):
    columns = [
        ("count", "Count", ","),
        ("accuracy", "Accuracy", ".2%"),
        ("nll", "NLL", ".4f"),
        ("brier", "Brier", ".4f"),
        ("mae", "MAE", ".4f"),
        ("rmse", "RMSE", ".4f"),
        ("mrr", "MRR", ".4f"),
        ("ndcg", "NDCG", ".4f"),
        ("hamming_loss", "Hamming", ".4f"),
        ("expected_level_mae", "Level MAE", ".4f"),
        ("temperature", "Temp", ".4g"),
    ]
    if temperatures:
        metrics = {
            kind: {
                **values,
                "temperature": temperatures.get(kind, temperatures["default"]),
            }
            for kind, values in metrics.items()
        }
    columns = [c for c in columns if any(c[0] in v for v in metrics.values())]
    labels = [label for _, label, _ in columns]
    rows = []
    for kind, values in metrics.items():
        cells = [
            format(values[k], fmt) if isinstance(values.get(k), (int, float)) else None
            for k, _, fmt in columns
        ]
        rows.append([kind, *cells])
    table(["Task", *labels], rows, numeric=labels)


def _keep_pytree_warning(record):
    """TorchAO 0.18 explicitly registers two enums now supported by PyTorch."""
    if (
        record.levelno != WARNING
        or not isinstance(record.args, tuple)
        or len(record.args) != 1
        or "register_constant() on Enum subclasses is deprecated" not in str(record.msg)
    ):
        return True
    enum = record.args[0]
    return (getattr(enum, "__module__", None), getattr(enum, "__name__", None)) not in {
        ("torchao.quantization.quantize_.common.kernel_preference", "KernelPreference"),
        ("torchao.prototype.mx_formats.config", "ScaleCalculationMode"),
    }


@contextmanager
def cli_diagnostics():
    """Keep known upstream import noise out of CLI output. Restore caller settings."""
    logger = getLogger("torch.utils._pytree")
    with warnings.catch_warnings():
        if not sys.warnoptions:
            # Python reports invalid escapes at compile time with the filename
            # as the module. Match only the regex example in TorchAO's docstring.
            warnings.filterwarnings(
                "ignore",
                message=r"^invalid escape sequence '\\\.'$",
                category=SyntaxWarning,
                module=r"^.*[/\\]torchao[/\\]quantization[/\\]quant_api(?:\.py)?$",
            )
        logger.addFilter(_keep_pytree_warning)
        try:
            yield
        finally:
            logger.removeFilter(_keep_pytree_warning)


def keep_load_warning(record):
    # AutoModel intentionally drops the language head. Only omit a report
    # whose entire table is that single row. Preserve mixed or unknown reports.
    message = record.getMessage()
    if " LOAD REPORT" not in message:
        return True
    rows = unstyled(message).partition("\nNotes:")[0].splitlines()[3:]
    return len(rows) != 1 or not re.fullmatch(
        r"lm_head\.weight\s*\|\s*UNEXPECTED[\s|]*", rows[0]
    )


@contextmanager
def quiet_progress():
    """Pause Transformers' nested progress bars for the duration of a CLI operation."""
    from transformers.utils import logging

    logger = getLogger("transformers.modeling_utils")
    enabled = logging.is_progress_bar_enabled()
    if enabled:
        logging.disable_progress_bar()
    logger.addFilter(keep_load_warning)
    try:
        yield
    finally:
        logger.removeFilter(keep_load_warning)
        if enabled:
            logging.enable_progress_bar()
