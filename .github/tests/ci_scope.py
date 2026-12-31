"""Select the CI suite. Only pushes and pull requests may take a shortcut."""

import json
import os
from pathlib import PurePosixPath
import subprocess

FULL = [
    {"python-version": "3.11", "dependencies": "locked"},
    {"python-version": "3.12", "dependencies": "locked"},
    {"python-version": "3.12", "dependencies": "latest"},
]


def documentation(path: str) -> bool:
    file = PurePosixPath(path)
    return (
        path in {"LICENSE", "CITATION.cff"}
        or (
            file.suffix == ".md"
            and (len(file.parts) == 1 or file.parts[0] in {"docs", ".github"})
        )
        or (path.startswith(".github/assets/") and file.suffix in {".svg", ".png"})
    )


def docs_only(base: str) -> bool:
    if not base or not base.strip("0"):
        return False
    # Include both sides of renames and every commit in the push or PR merge.
    diff = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"],
        stdout=subprocess.PIPE,
    )
    if diff.returncode or not diff.stdout:
        return False
    return all(
        documentation(os.fsdecode(path))
        for path in diff.stdout.rstrip(b"\0").split(b"\0")
    )


def select(event: str, repository: str, base: str):
    if event not in {"push", "pull_request"}:
        return "full", FULL
    if docs_only(base):
        return "docs", []
    # Pushes run on Python 3.11 and pull requests on 3.12, covering both supported versions.
    version = "3.11" if event == "push" and repository == "SolDawn/Puzuo" else "3.12"
    return "quick", [{"python-version": version, "dependencies": "locked"}]


if __name__ == "__main__":
    suite, matrix = select(
        os.environ["GITHUB_EVENT_NAME"],
        os.environ["GITHUB_REPOSITORY"],
        os.environ["BASE_SHA"],
    )
    print(f"Selected {suite} checks", matrix)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"suite={suite}", file=output)
        print(f"matrix={json.dumps(matrix)}", file=output)
