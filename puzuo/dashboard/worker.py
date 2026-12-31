"""Persist a job exit code even when the launching dashboard was restarted."""

from pathlib import Path
import os
import runpy
import sys
from .jobs import now
from ..runs.storage import write_json


def run():
    path = Path(os.environ["PUZUO_STOP_FILE"]).parent / "exit.json"
    sys.argv.pop(0)
    code = 1
    try:
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        raise
    finally:
        write_json(path, {"code": code, "finished_at": now()})


if __name__ == "__main__":
    run()
