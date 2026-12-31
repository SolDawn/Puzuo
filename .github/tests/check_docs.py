"""Check local Markdown link targets and SVG syntax without the model runtime."""

from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

links = re.compile(r'\]\(([^)]+)\)|(?:href|src|srcset)="([^"]+)"')
tracked = subprocess.check_output(
    ["git", "ls-files", "-z", "*.md", ".github/assets/*.svg"]
)
missing = []
for name in tracked.decode().split("\0"):
    if not name:
        continue
    file = Path(name)
    if file.suffix == ".svg":
        ET.parse(file)
        continue
    fence = None
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        marker = line.lstrip()[:3]
        if marker in {"```", "~~~"}:
            if fence is None or fence == marker:
                fence = marker if fence is None else None
            continue
        if fence:
            continue
        for markdown, html in links.findall(line):
            parts = (markdown or html).split()
            if not parts:
                continue
            url = urlsplit(parts[0].strip("<>"))
            if url.scheme or url.netloc or not url.path:
                continue
            path = unquote(url.path)
            target = (
                Path(path.lstrip("/")) if path.startswith("/") else file.parent / path
            )
            if not target.resolve().is_relative_to(Path.cwd()) or not target.exists():
                missing.append(f"{name}:{number} missing target {path}")

if missing:
    raise SystemExit("\n".join(missing))
